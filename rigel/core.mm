// Rigel's native core: the smallest layer that lets Python drive the Mac's GPU at full speed.
//
// What it does
//   Python records a list of GPU steps once (a "tape": which kernel, which buffers, how many threads) and then replays
//   it with one call. Replaying costs the CPU about half a microsecond per step, and all steps go to the GPU in a single
//   submission, so nothing is lost between steps and other programs cannot squeeze in between them.
//   Buffers live in memory shared by CPU and GPU, so Python sees them as NumPy arrays without copying.
//
// Build: python -m rigel.build  (runs clang++ and writes rigel/_core.dylib)
// It changes nothing outside this process.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct Binding {
  int32_t buffer;  // buffer id
  uint64_t offset;
};

struct Step {
  int32_t pipeline;
  std::vector<Binding> bind;       // argument i of the kernel is bind[i]
  std::vector<uint8_t> constants;  // small values passed by copy, at argument index bind.size()
  MTLSize groups, group;           // number of threadgroups, threads per threadgroup
  int32_t indirect = -1;           // buffer id that holds the number of threadgroups, or -1
  uint64_t indirect_offset = 0;
  bool barrier;                    // wait for earlier steps to finish writing
  uint32_t scratch = 0;            // bytes of memory shared by the threads of one group (argument threadgroup(0))
};

struct Core {
  id<MTLDevice> device;
  std::vector<id<MTLCommandQueue>> queues;  // work in different queues may overlap on the GPU
  id<MTLResidencySet> resident;  // buffers the GPU keeps ready, so a submission does not have to map them again
  bool resident_dirty = false;
  std::vector<id<MTLLibrary>> libraries;
  std::vector<id<MTLComputePipelineState>> pipelines;
  std::unordered_map<int32_t, id<MTLBuffer>> buffers;
  int32_t next_buffer = 1;
  std::unordered_map<int32_t, std::vector<Step>> tapes;
  int32_t next_tape = 1;
  std::unordered_map<int64_t, id<MTLCommandBuffer>> running;
  int64_t next_ticket = 1;
  std::mutex lock;
};

Core* core = nullptr;
thread_local std::string last_error;  // of the calling thread, so that threads do not read each other's

int64_t fail(const std::string& why) {
  last_error = why;
  return -1;
}

int32_t keep(id<MTLBuffer> b) {
  int32_t id = core->next_buffer++;
  core->buffers[id] = b;
  if (core->resident) {
    [core->resident addAllocation:b];
    core->resident_dirty = true;
  }
  return id;
}

}  // namespace

extern "C" {

// Opens the GPU. Safe to call more than once. Returns 0, or -1 if there is no Metal GPU.
int rg_open() {
  if (core) return 0;
  @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    if (!d) return -1;
    core = new Core();
    core->device = d;
    NSError* err = nil;
    core->resident = [d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
  }
  return 0;
}

const char* rg_error() { return last_error.c_str(); }
const char* rg_device() { return core->device.name.UTF8String; }
uint64_t rg_working_set() { return core->device.recommendedMaxWorkingSetSize; }
uint64_t rg_allocated() { return core->device.currentAllocatedSize; }

// ---- kernels ----

int64_t rg_library(const char* source) {
  std::lock_guard<std::mutex> g(core->lock);
  @autoreleasepool {
    NSError* err = nil;
    MTLCompileOptions* o = [MTLCompileOptions new];
    o.mathMode = MTLMathModeFast;
    id<MTLLibrary> lib = [core->device newLibraryWithSource:[NSString stringWithUTF8String:source] options:o error:&err];
    if (!lib) return fail(err.localizedDescription.UTF8String);
    core->libraries.push_back(lib);
    return (int64_t)core->libraries.size() - 1;
  }
}

// One kernel with its compile-time settings. kinds: 0 int, 1 bool, 2 float; values holds the raw 4 bytes of each.
int64_t rg_pipeline(int32_t library, const char* name, int32_t n, const int32_t* index, const int32_t* kind, const uint32_t* value) {
  std::lock_guard<std::mutex> g(core->lock);
  @autoreleasepool {
    NSError* err = nil;
    MTLFunctionConstantValues* c = [MTLFunctionConstantValues new];
    for (int i = 0; i < n; i++) {
      bool flag = value[i] != 0;
      if (kind[i] == 1) [c setConstantValue:&flag type:MTLDataTypeBool atIndex:index[i]];
      else [c setConstantValue:&value[i] type:kind[i] == 2 ? MTLDataTypeFloat : MTLDataTypeInt atIndex:index[i]];
    }
    id<MTLFunction> f = [core->libraries.at(library) newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:c error:&err];
    if (!f) return fail(std::string(name) + ": " + (err ? err.localizedDescription.UTF8String : "no such kernel"));
    id<MTLComputePipelineState> p = [core->device newComputePipelineStateWithFunction:f error:&err];
    if (!p) return fail(std::string(name) + ": " + err.localizedDescription.UTF8String);
    core->pipelines.push_back(p);
    return (int64_t)core->pipelines.size() - 1;
  }
}

int32_t rg_pipeline_max_threads(int32_t p) {
  std::lock_guard<std::mutex> g(core->lock);
  return (int32_t)core->pipelines.at(p).maxTotalThreadsPerThreadgroup;
}

// ---- memory ----

int64_t rg_buffer(uint64_t bytes) {
  std::lock_guard<std::mutex> g(core->lock);
  @autoreleasepool {
    id<MTLBuffer> b = [core->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) return fail("the GPU could not allocate " + std::to_string(bytes) + " bytes");
    return keep(b);
  }
}

// Uses memory that already exists (a mapped file, another library's array) without copying. The start must lie on a
// 16 KB page, and the owner must keep the memory alive.
int64_t rg_wrap(void* start, uint64_t bytes) {
  std::lock_guard<std::mutex> g(core->lock);
  @autoreleasepool {
    id<MTLBuffer> b = [core->device newBufferWithBytesNoCopy:start length:bytes options:MTLResourceStorageModeShared deallocator:nil];
    if (!b) return fail("this memory cannot be shared with the GPU (it must start on a 16 KB page)");
    return keep(b);
  }
}

void* rg_pointer(int32_t id) {
  std::lock_guard<std::mutex> g(core->lock);
  @autoreleasepool {  // without it, asking for the address keeps the buffer alive for good
    return core->buffers.at(id).contents;
  }
}

void rg_release(int32_t id) {
  std::lock_guard<std::mutex> g(core->lock);
  auto it = core->buffers.find(id);
  if (it == core->buffers.end()) return;
  @autoreleasepool {
    if (core->resident) {
      const bool large = it->second.length >= 1 << 20;
      if (large) [core->resident endResidency];  // otherwise macOS keeps the memory pinned; rg_submit asks for the rest again
      [core->resident removeAllocation:it->second];
      if (large) [core->resident commit];
      core->resident_dirty = true;
    }
    core->buffers.erase(it);
  }
}

// ---- tapes ----

int32_t rg_tape() {
  std::lock_guard<std::mutex> g(core->lock);
  int32_t id = core->next_tape++;
  core->tapes[id] = {};
  return id;
}

void rg_tape_release(int32_t id) {
  std::lock_guard<std::mutex> g(core->lock);
  core->tapes.erase(id);
}

int32_t rg_tape_size(int32_t id) {
  std::lock_guard<std::mutex> g(core->lock);
  return (int32_t)core->tapes.at(id).size();
}

// Adds a step to a tape. Returns 0, or -1 if it cannot be run.
int32_t rg_step(int32_t tape, int32_t pipeline, int32_t n, const int32_t* buffers, const uint64_t* offsets, const void* constants,
             int32_t constant_bytes, const uint64_t* groups, const uint64_t* group, int32_t indirect, uint64_t indirect_offset, int32_t barrier,
             uint32_t scratch) {
  std::lock_guard<std::mutex> g(core->lock);
  if (n + (constant_bytes > 0) > 31) return (int32_t)fail("a step can have at most 31 arguments");
  for (int i = 0; i < n; i++)
    if (!core->buffers.count(buffers[i])) return (int32_t)fail("a step uses memory that has been given back");
  Step s;
  s.pipeline = pipeline;
  for (int i = 0; i < n; i++) s.bind.push_back({buffers[i], offsets[i]});
  s.constants.assign((const uint8_t*)constants, (const uint8_t*)constants + constant_bytes);
  s.groups = MTLSizeMake(groups[0], groups[1], groups[2]);
  s.group = MTLSizeMake(group[0], group[1], group[2]);
  s.indirect = indirect;
  s.indirect_offset = indirect_offset;
  s.barrier = barrier != 0;
  s.scratch = (scratch + 15) / 16 * 16;
  core->tapes.at(tape).push_back(std::move(s));
  return 0;
}

// Replays tapes in order, the whole list `repeats` times, as one GPU submission, and returns at once. `ticket` gets its number:
// the caller has the place for it before anything is sent, so that no submission can ever be without an owner.
// Submissions to one queue run one after the other; the caller must make sure that different queues do not touch the same data.
int64_t rg_submit(const int32_t* tapes, int32_t n, int32_t repeats, int32_t queue, int64_t* ticket) {
  std::lock_guard<std::mutex> g(core->lock);
  if (queue < 0) return fail("a queue's number cannot be negative");
  @autoreleasepool {
    while ((int32_t)core->queues.size() <= queue) {
      id<MTLCommandQueue> fresh = [core->device newCommandQueue];
      if (!fresh) return fail("the GPU gave no queue");
      core->queues.push_back(fresh);
      if (core->resident) [core->queues.back() addResidencySet:core->resident];
    }
    if (core->resident_dirty) {
      [core->resident commit];
      [core->resident requestResidency];
      core->resident_dirty = false;
    }
    id<MTLCommandBuffer> cb = [core->queues[queue] commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!e) return fail("the GPU takes no more work");
    int32_t pipeline = -1;
    std::vector<Binding> bound(31, Binding{-1, 0});  // what each argument slot holds now, to skip repeats
    bool first = true;
    for (int32_t r = 0; r < repeats; r++) {
      for (int32_t t = 0; t < n; t++) {
        for (const Step& s : core->tapes.at(tapes[t])) {
          if (s.pipeline != pipeline) {
            pipeline = s.pipeline;
            [e setComputePipelineState:core->pipelines[pipeline]];
          }
          if (s.barrier && !first) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
          first = false;
          for (size_t i = 0; i < s.bind.size(); i++) {
            const Binding& b = s.bind[i];
            if (bound[i].buffer == b.buffer && bound[i].offset == b.offset) continue;
            if (bound[i].buffer == b.buffer) [e setBufferOffset:b.offset atIndex:i];
            else [e setBuffer:core->buffers.at(b.buffer) offset:b.offset atIndex:i];
            bound[i] = b;
          }
          if (!s.constants.empty()) {
            [e setBytes:s.constants.data() length:s.constants.size() atIndex:s.bind.size()];
            bound[s.bind.size()] = {-1, 0};
          }
          if (s.scratch) [e setThreadgroupMemoryLength:s.scratch atIndex:0];
          if (s.indirect >= 0)
            [e dispatchThreadgroupsWithIndirectBuffer:core->buffers.at(s.indirect) indirectBufferOffset:s.indirect_offset threadsPerThreadgroup:s.group];
          else if (s.groups.width && s.groups.height && s.groups.depth)
            [e dispatchThreadgroups:s.groups threadsPerThreadgroup:s.group];
        }
      }
    }
    [e endEncoding];
    [cb commit];
    *ticket = core->next_ticket++;
    core->running[*ticket] = cb;
    return 0;
  }
}

// Waits for a submission, as often as asked. Returns the seconds the GPU spent on it, or -1 with rg_error() set if it failed.
double rg_wait(int64_t ticket) {
  id<MTLCommandBuffer> cb;
  {
    std::lock_guard<std::mutex> g(core->lock);
    auto it = core->running.find(ticket);
    if (it == core->running.end()) return (double)fail("no such submission");
    cb = it->second;
  }
  @autoreleasepool {
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) return (double)fail(cb.error ? cb.error.localizedDescription.UTF8String : "the GPU gave up");
    return cb.GPUEndTime - cb.GPUStartTime;
  }
}

// Waits for everything that is still on its way.
void rg_drain() {
  std::vector<id<MTLCommandBuffer>> all;
  {
    std::lock_guard<std::mutex> g(core->lock);
    for (const auto& [ticket, cb] : core->running) all.push_back(cb);
  }
  @autoreleasepool {
    for (id<MTLCommandBuffer> cb : all) [cb waitUntilCompleted];
  }
}

// Waits for a submission and forgets it. Only then may the memory it uses be given back.
void rg_forget(int64_t ticket) {
  rg_wait(ticket);
  std::lock_guard<std::mutex> g(core->lock);
  core->running.erase(ticket);
}

}  // extern "C"
