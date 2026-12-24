/*
 * relish-chain: captured draws and compute dispatches (relish-metal's relish-nmb-capture), again, one after another in one
 * command buffer as the app does, and whether the GPU got through them:
 *
 *   relish-chain LIB_DIR FRAMES CAPTURE_DIR [CAPTURE_DIR...]
 *
 * One line: "HUNG" (the kernel reset the GPU while this ran: kern.sweet_gpu_stuck), or "ok", the frame it stopped at, the
 * frames' times and the mean of the last output. Stops at the first hang. A step reads an earlier step's output where size
 * and format match, else its captured picture. An 828x1792-like last target (BGRA8, over 512 wide) is a linear texture over
 * a no-copy buffer, as an app's drawable is here, three of them in turn. CHAIN_INFLIGHT=N frames in flight (default 2).
 * CHAIN_OWN=1: every step reads its captured pictures. IR3_SHADER_DEBUG / FD_MESA_DEBUG reach the driver.
 * Re-runnable: keeps nothing. Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

static NSUInteger num(id o) { return [o isKindOfClass:[NSNumber class]] ? [o unsignedIntegerValue] : 0; }
static double dnum(id o) { return [o isKindOfClass:[NSNumber class]] ? [o doubleValue] : 0; }

static NSData *hexData(NSString *h)
{
   NSMutableData *d = [NSMutableData dataWithLength:h.length / 2];
   uint8_t *p = d.mutableBytes;
   const char *s = h.UTF8String;
   for (NSUInteger i = 0; i + 1 < h.length; i += 2) {
      char b[3] = {s[i], s[i + 1], 0};
      p[i / 2] = (uint8_t)strtoul(b, NULL, 16);
   }
   return d;
}

/* "N waits over 250 ms, M GPU resets", then the waits */
static long resets(void)
{
   static char s[65536];
   memset(s, 0, sizeof(s));
   size_t n = sizeof(s) - 1;
   if (sysctlbyname("kern.sweet_gpu_stuck", s, &n, NULL, 0))
      return -1;
   const char *c = strchr(s, ',');
   return c ? strtol(c + 1, NULL, 10) : -1;
}

static id<MTLTexture> make(id<MTLDevice> dev, NSUInteger f, NSUInteger w, NSUInteger h, NSUInteger usage)
{
   MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)f width:w height:h mipmapped:NO];
   d.usage = (MTLTextureUsage)usage;
   return [dev newTextureWithDescriptor:d];
}

/* as an app's drawable here: the caller's pages, a linear texture over them */
static id<MTLTexture> drawable(id<MTLDevice> dev, NSUInteger f, NSUInteger w, NSUInteger h)
{
   NSUInteger row = (w * 4 + 63) & ~(NSUInteger)63, size = (row * h + 16383) & ~(NSUInteger)16383;
   vm_address_t a = 0;
   if (vm_allocate(mach_task_self(), &a, size, VM_FLAGS_ANYWHERE))
      return nil;
   id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(void *)a length:size options:MTLResourceStorageModeShared
                                       deallocator:^(void *p, NSUInteger n) { vm_deallocate(mach_task_self(), (vm_address_t)p, n); }];
   MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)f width:w height:h mipmapped:NO];
   d.usage = MTLTextureUsageRenderTarget;
   d.storageMode = MTLStorageModeShared;
   return [b newTextureWithDescriptor:d offset:0 bytesPerRow:row];
}

static id<MTLLibrary> library(id<MTLDevice> dev, const char *dir, NSString *name, NSMutableDictionary *libs)
{
   id<MTLLibrary> lib = libs[name];
   if (!lib) {
      NSError *e = nil;
      lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[@(dir) stringByAppendingPathComponent:name]] error:&e];
      if (lib)
         libs[name] = lib;
      else
         printf("library %s: %s\n", name.UTF8String, e.localizedDescription.UTF8String ?: "?");
   }
   return lib;
}

static id<MTLFunction> function(id<MTLLibrary> lib, NSString *name, NSArray *constants)
{
   MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
   for (NSDictionary *c in constants)
      [cv setConstantValue:hexData(c[@"hex"]).bytes type:(MTLDataType)num(c[@"type"]) atIndex:num(c[@"index"])];
   NSError *e = nil;
   id<MTLFunction> f = constants.count ? [lib newFunctionWithName:name constantValues:cv error:&e] : [lib newFunctionWithName:name];
   if (!f)
      printf("function %s: %s\n", name.UTF8String, e.localizedDescription.UTF8String ?: "?");
   return f;
}

int main(int argc, char **argv)
{
   @autoreleasepool {
      setvbuf(stdout, NULL, _IONBF, 0);
      if (argc < 4) {
         fprintf(stderr, "usage: relish-chain LIB_DIR FRAMES CAPTURE_DIR...\n");
         return 2;
      }
      int frames = atoi(argv[2]);
      int inflight = getenv("CHAIN_INFLIGHT") ? atoi(getenv("CHAIN_INFLIGHT")) : 2;
      bool own = getenv("CHAIN_OWN") != NULL;
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      if (!dev) {
         printf("no Metal device\n");
         return 1;
      }
      NSMutableDictionary *libs = [NSMutableDictionary dictionary], *outputs = [NSMutableDictionary dictionary];
      NSMutableArray *steps = [NSMutableArray array];
      id<MTLTexture> last = nil;
      for (int a = 3; a < argc; a++) {
         NSString *dir = @(argv[a]);
         NSData *json = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"capture.json"]];
         NSDictionary *cap = json ? [NSJSONSerialization JSONObjectWithData:json options:0 error:nil] : nil;
         NSDictionary *p = cap[@"pipeline"];
         if (!p) {
            printf("%s: no capture\n", argv[a]);
            return 1;
         }
         bool compute = [p[@"kind"] isEqual:@"compute"];
         NSMutableDictionary *s = [NSMutableDictionary dictionary];
         s[@"cap"] = cap;
         NSError *e = nil;
         id<MTLLibrary> lib = library(dev, argv[1], p[@"library"], libs);
         if (!lib)
            return 1;
         if (compute) {
            id<MTLFunction> f = function(lib, p[@"function"], p[@"constants"]);
            id<MTLComputePipelineState> pso = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
            if (pso)
               s[@"compute"] = pso;
         } else {
            id<MTLLibrary> fl = library(dev, argv[1], p[@"fragment_library"], libs);
            MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = function(lib, p[@"vertex"], p[@"vertex_constants"]);
            d.fragmentFunction = function(fl, p[@"fragment"], p[@"fragment_constants"]);
            for (NSDictionary *c in p[@"colors"])
               d.colorAttachments[num(c[@"index"])].pixelFormat = (MTLPixelFormat)num(c[@"format"]);
            MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
            for (NSDictionary *x in p[@"attributes"]) {
               v.attributes[num(x[@"index"])].format = (MTLVertexFormat)num(x[@"format"]);
               v.attributes[num(x[@"index"])].offset = num(x[@"offset"]);
               v.attributes[num(x[@"index"])].bufferIndex = num(x[@"buffer"]);
            }
            for (NSDictionary *x in p[@"layouts"]) {
               v.layouts[num(x[@"index"])].stride = num(x[@"stride"]);
               v.layouts[num(x[@"index"])].stepFunction = (MTLVertexStepFunction)num(x[@"step_function"]);
               v.layouts[num(x[@"index"])].stepRate = num(x[@"step_rate"]);
            }
            d.vertexDescriptor = v;
            id<MTLRenderPipelineState> pso = d.vertexFunction && d.fragmentFunction
                                                ? [dev newRenderPipelineStateWithDescriptor:d error:&e] : nil;
            if (pso)
               s[@"render"] = pso;
         }
         if (!s[@"compute"] && !s[@"render"]) {
            printf("%s: pipeline: %s\n", [cap[@"label"] UTF8String], e.localizedDescription.UTF8String ?: "?");
            return 1;
         }
         /* inputs first (an earlier step's output of the same size and format), then this step's own output */
         NSMutableDictionary *tex = [NSMutableDictionary dictionary];
         id<MTLTexture> out = nil;
         for (NSDictionary *x in cap[@"textures"]) {
            NSUInteger w = num(x[@"width"]), h = num(x[@"height"]), f = num(x[@"format"]);
            NSString *k = [NSString stringWithFormat:@"%lux%lu/%lu", (unsigned long)w, (unsigned long)h, (unsigned long)f];
            bool dest = compute && num(x[@"index"]) == 0;
            id<MTLTexture> t = dest || own ? nil : outputs[k];
            if (!t) {
               t = make(dev, f, w, h, num(x[@"usage"]));
               NSDictionary *fl = [x[@"files"] firstObject];
               NSData *data = fl ? [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:fl[@"file"]]] : nil;
               if (t && data.length)
                  [t replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:data.bytes
                       bytesPerRow:num(fl[@"bytes_per_row"])];
            }
            if (!t) {
               printf("a texture could not be made (%s)\n", k.UTF8String);
               return 1;
            }
            tex[x[@"index"]] = t;
            if (dest)
               out = t;
         }
         if (!compute) {
            NSDictionary *tg = cap[@"target"];
            NSUInteger w = num(tg[@"width"]), h = num(tg[@"height"]), f = num(tg[@"format"]);
            NSMutableArray *targets = [NSMutableArray array];
            if (f == 80 && w > 512)
               for (int i = 0; i < 3; i++) {
                  id<MTLTexture> t = drawable(dev, f, w, h);
                  if (t)
                     [targets addObject:t];
               }
            else if ((out = make(dev, f, w, h, 7)))
               [targets addObject:out];
            if (!targets.count) {
               printf("no render target\n");
               return 1;
            }
            s[@"targets"] = targets;
         }
         if (out) {
            outputs[[NSString stringWithFormat:@"%lux%lu/%lu", (unsigned long)out.width, (unsigned long)out.height,
                                               (unsigned long)out.pixelFormat]] = out;
            if (out.pixelFormat == MTLPixelFormatRGBA16Float)
               last = out;
         }
         s[@"tex"] = tex;
         NSMutableDictionary *smp = [NSMutableDictionary dictionary];
         for (NSDictionary *x in cap[@"samplers"]) {
            NSDictionary *sd = x[@"descriptor"];
            MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
            d.minFilter = (MTLSamplerMinMagFilter)num(sd[@"min_filter"]);
            d.magFilter = (MTLSamplerMinMagFilter)num(sd[@"mag_filter"]);
            d.sAddressMode = (MTLSamplerAddressMode)num(sd[@"s_address"]);
            d.tAddressMode = (MTLSamplerAddressMode)num(sd[@"t_address"]);
            d.rAddressMode = (MTLSamplerAddressMode)num(sd[@"r_address"]);
            d.normalizedCoordinates = num(sd[@"normalized"]) != 0;
            smp[x[@"index"]] = [dev newSamplerStateWithDescriptor:d];
         }
         s[@"smp"] = smp;
         NSMutableDictionary *files = [NSMutableDictionary dictionary];
         NSMutableArray *names = [NSMutableArray array];
         for (NSDictionary *b in cap[@"buffers"])
            [names addObject:b[@"file"]];
         if ([cap[@"draw"][@"index_file"] isKindOfClass:[NSString class]])
            [names addObject:cap[@"draw"][@"index_file"]];
         for (NSString *n in names) {
            NSData *d = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:n]];
            if (d.length)
               files[n] = [dev newBufferWithBytes:d.bytes length:d.length options:MTLResourceStorageModeShared];
         }
         s[@"files"] = files;
         [steps addObject:s];
      }

      id<MTLCommandQueue> q = [dev newCommandQueue];
      long before = resets(), now = before;
      NSMutableArray *pending = [NSMutableArray array];
      double worst = 0, total = 0;
      int i = 0;
      const char *error = NULL;
      for (; i < frames && now == before; i++) {
         CFAbsoluteTime t = CFAbsoluteTimeGetCurrent();
         id<MTLCommandBuffer> cb = [q commandBuffer];
         id<MTLComputeCommandEncoder> enc = nil;
         for (NSDictionary *s in steps) {
            NSDictionary *cap = s[@"cap"], *dr = cap[@"draw"];
            if (s[@"compute"]) {
               if (!enc)
                  enc = [cb computeCommandEncoder];
               [enc setComputePipelineState:s[@"compute"]];
               for (NSNumber *k in s[@"tex"])
                  [enc setTexture:s[@"tex"][k] atIndex:k.unsignedIntegerValue];
               for (NSNumber *k in s[@"smp"])
                  [enc setSamplerState:s[@"smp"][k] atIndex:k.unsignedIntegerValue];
               for (NSDictionary *b in cap[@"bytes"]) {
                  NSData *d = hexData(b[@"hex"]);
                  [enc setBytes:d.bytes length:d.length atIndex:num(b[@"index"])];
               }
               NSArray *g = dr[@"grid"], *pg = dr[@"per_group"];
               [enc dispatchThreadgroups:MTLSizeMake(num(g[0]), num(g[1]), num(g[2]))
                   threadsPerThreadgroup:MTLSizeMake(num(pg[0]), num(pg[1]), num(pg[2]))];
               continue;
            }
            [enc endEncoding];
            enc = nil;
            NSArray *targets = s[@"targets"], *cc = cap[@"target"][@"clear"];
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = targets[(NSUInteger)i % targets.count];
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(dnum(cc[0]), dnum(cc[1]), dnum(cc[2]), dnum(cc[3]));
            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
            [re setRenderPipelineState:s[@"render"]];
            for (NSDictionary *b in cap[@"buffers"]) {
               if (num(b[@"stage"]) == 1)
                  [re setVertexBuffer:s[@"files"][b[@"file"]] offset:num(b[@"offset"]) atIndex:num(b[@"index"])];
               else
                  [re setFragmentBuffer:s[@"files"][b[@"file"]] offset:num(b[@"offset"]) atIndex:num(b[@"index"])];
            }
            for (NSDictionary *b in cap[@"bytes"]) {
               NSData *d = hexData(b[@"hex"]);
               if (num(b[@"stage"]) == 1)
                  [re setVertexBytes:d.bytes length:d.length atIndex:num(b[@"index"])];
               else
                  [re setFragmentBytes:d.bytes length:d.length atIndex:num(b[@"index"])];
            }
            for (NSNumber *k in s[@"tex"])
               [re setFragmentTexture:s[@"tex"][k] atIndex:k.unsignedIntegerValue];
            [re drawIndexedPrimitives:(MTLPrimitiveType)num(dr[@"primitive"]) indexCount:num(dr[@"count"])
                            indexType:(MTLIndexType)num(dr[@"index_type"]) indexBuffer:s[@"files"][dr[@"index_file"]]
                    indexBufferOffset:num(dr[@"index_offset"]) instanceCount:MAX(1, num(dr[@"instances"]))];
            [re endEncoding];
         }
         [enc endEncoding];
         [cb commit];
         [pending addObject:cb];
         while ((int)pending.count >= MAX(1, inflight)) {
            id<MTLCommandBuffer> old = pending[0];
            [old waitUntilCompleted];
            if (old.status == MTLCommandBufferStatusError)
               error = "command buffer error";
            [pending removeObjectAtIndex:0];
         }
         double ms = (CFAbsoluteTimeGetCurrent() - t) * 1000;
         worst = MAX(worst, ms), total += ms;
         now = resets();
      }
      for (id<MTLCommandBuffer> cb in pending)
         [cb waitUntilCompleted];
      now = resets();
      double mean = 0;
      if (now == before && last) {
         NSUInteger w = last.width, h = last.height;
         NSMutableData *px = [NSMutableData dataWithLength:w * h * 8];
         [last getBytes:px.mutableBytes bytesPerRow:w * 8 fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
         const __fp16 *v = px.bytes;
         for (NSUInteger k = 0; k < w * h * 4; k++)
            mean += v[k] == v[k] ? v[k] : 0;
         mean /= (double)(w * h * 4);
      }
      printf("%s frame %3d of %d, %.1f ms a frame, worst %.0f, mean %.4f%s%s\n", now != before ? "HUNG" : "ok  ", i, frames,
             total / MAX(1, i), worst, mean, error ? ", " : "", error ?: "");
      return now != before ? 3 : 0;
   }
}
