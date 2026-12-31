/*
 * relish-loop: captured draws (relish-nmb-capture) again and again, one after another in one command buffer, each into its own target, and each result
 * compared with the same draw made alone. For a draw that is right by itself (relish-replay) and goes missing now and then among others.
 *
 *   relish-loop LIB_DIR FRAMES CAPTURE_DIR [CAPTURE_DIR...]
 *
 * One line a capture: how many of FRAMES came out as it does alone, how many left the target as it was, how many something else.
 * LOOP_ORDER=same: always in the order given (else each frame starts one further on). LOOP_REST=MS: a pause before each frame.
 * LOOP_COPY=1: the buffers' bytes written anew each frame.
 * LOOP_SHARE=N: all draws read the same N sets of buffers, filled anew for each (a stale cache shows).
 * LOOP_BETWEEN=FILE: plain draws before each captured one, in its pass and after it (FILE: relish_loop.metal, compiled).
 * LOOP_CHURN=1: with LOOP_BETWEEN, a new texture for most of those draws (about 750 a frame); N: only for the first N of a pass.
 * LOOP_SHOW=1: a line a frame, a mark a draw (. right, 0 empty, ? else).
 * LOOP_LINEAR=1: targets over the caller's pages, as a screen's buffer. LOOP_LOAD=1: the draw in a second pass that loads the first one's picture.
 * IR3_SHADER_DEBUG and FD_MESA_DEBUG reach the driver (with RELISH_NO_SHADER_CACHE=1). Shows nothing, keeps nothing.
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static NSUInteger num(id o) { return [o isKindOfClass:[NSNumber class]] ? [o unsignedIntegerValue] : 0; }
static double dnum(id o) { return [o isKindOfClass:[NSNumber class]] ? [o doubleValue] : 0; }

@interface Step : NSObject
@property NSDictionary *cap;
@property id<MTLRenderPipelineState> pso;
@property NSMutableDictionary *tex, *smp, *files, *bytes;
@property id<MTLTexture> target;
@property id<MTLBuffer> back;
@property NSUInteger x, y, w, h;
@property NSData *alone;
@property int same, empty, other;
@end
@implementation Step
@end

static id<MTLFunction> function(NSArray<id<MTLLibrary>> *libs, NSString *name)
{
   for (id<MTLLibrary> l in libs)
      if ([l.functionNames containsObject:name])
         return [l newFunctionWithName:name];
   printf("no library has %s\n", name.UTF8String);
   return nil;
}

static Step *load(id<MTLDevice> dev, NSArray *libs, NSString *dir)
{
   NSData *json = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"capture.json"]];
   NSDictionary *c = json ? [NSJSONSerialization JSONObjectWithData:json options:0 error:nil] : nil, *p = c[@"pipeline"];
   if (!p || ![p[@"vertex"] isKindOfClass:[NSString class]])
      return nil;
   Step *s = [Step new];
   s.cap = c;
   MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
   d.vertexFunction = function(libs, p[@"vertex"]), d.fragmentFunction = function(libs, p[@"fragment"]);
   for (NSDictionary *a in p[@"colors"]) {
      MTLRenderPipelineColorAttachmentDescriptor *x = d.colorAttachments[num(a[@"index"])];
      x.pixelFormat = (MTLPixelFormat)num(a[@"format"]), x.writeMask = num(a[@"write_mask"]), x.blendingEnabled = num(a[@"blending"]) != 0;
      x.sourceRGBBlendFactor = (MTLBlendFactor)num(a[@"src_rgb"]), x.destinationRGBBlendFactor = (MTLBlendFactor)num(a[@"dst_rgb"]);
      x.sourceAlphaBlendFactor = (MTLBlendFactor)num(a[@"src_a"]), x.destinationAlphaBlendFactor = (MTLBlendFactor)num(a[@"dst_a"]);
      x.rgbBlendOperation = (MTLBlendOperation)num(a[@"rgb_op"]), x.alphaBlendOperation = (MTLBlendOperation)num(a[@"a_op"]);
   }
   MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
   for (NSDictionary *a in p[@"attributes"]) {
      MTLVertexAttributeDescriptor *x = v.attributes[num(a[@"index"])];
      x.format = (MTLVertexFormat)num(a[@"format"]), x.offset = num(a[@"offset"]), x.bufferIndex = num(a[@"buffer"]);
   }
   for (NSDictionary *a in p[@"layouts"]) {
      MTLVertexBufferLayoutDescriptor *x = v.layouts[num(a[@"index"])];
      x.stride = num(a[@"stride"]), x.stepFunction = (MTLVertexStepFunction)num(a[@"step_function"]), x.stepRate = num(a[@"step_rate"]);
   }
   d.vertexDescriptor = v;
   NSError *e = nil;
   s.pso = d.vertexFunction && d.fragmentFunction ? [dev newRenderPipelineStateWithDescriptor:d error:&e] : nil;
   if (!s.pso) {
      printf("%s: %s\n", dir.UTF8String, e.localizedDescription.UTF8String ?: "no pipeline");
      return nil;
   }
   s.tex = [NSMutableDictionary dictionary], s.smp = [NSMutableDictionary dictionary], s.files = [NSMutableDictionary dictionary], s.bytes = [NSMutableDictionary dictionary];
   for (NSDictionary *t in c[@"textures"]) {
      MTLTextureDescriptor *x = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)num(t[@"format"]) width:num(t[@"width"]) height:num(t[@"height"]) mipmapped:NO];
      x.mipmapLevelCount = MAX(1, num(t[@"levels"])), x.usage = num(t[@"usage"]);
      id<MTLTexture> made = [dev newTextureWithDescriptor:x];
      for (NSDictionary *f in t[@"files"]) {
         NSData *b = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:f[@"file"]]];
         NSUInteger l = num(f[@"level"]);
         [made replaceRegion:MTLRegionMake2D(0, 0, MAX(1, x.width >> l), MAX(1, x.height >> l)) mipmapLevel:l withBytes:b.bytes bytesPerRow:num(f[@"bytes_per_row"])];
      }
      s.tex[@(num(t[@"stage"]) * 100 + num(t[@"index"]))] = made;
   }
   for (NSDictionary *t in c[@"samplers"]) {
      NSDictionary *q = t[@"descriptor"];
      MTLSamplerDescriptor *x = [MTLSamplerDescriptor new];
      x.minFilter = num(q[@"min_filter"]), x.magFilter = num(q[@"mag_filter"]), x.mipFilter = num(q[@"mip_filter"]);
      x.sAddressMode = num(q[@"s_address"]), x.tAddressMode = num(q[@"t_address"]), x.normalizedCoordinates = num(q[@"normalized"]) != 0;
      s.smp[@(num(t[@"stage"]) * 100 + num(t[@"index"]))] = [dev newSamplerStateWithDescriptor:x];
   }
   NSMutableSet *names = [NSMutableSet set];
   for (NSDictionary *b in c[@"buffers"])
      [names addObject:b[@"file"]];
   if (c[@"draw"][@"index_file"])
      [names addObject:c[@"draw"][@"index_file"]];
   for (NSString *n in names) {
      NSData *b = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:n]];
      if (b.length)
         s.files[n] = [dev newBufferWithBytes:b.bytes length:b.length options:MTLResourceStorageModeShared], s.bytes[n] = b;
   }
   NSDictionary *g = c[@"target"];
   NSArray *r = c[@"scissor"];
   s.x = num(r[0]), s.y = num(r[1]), s.w = num(r[2]), s.h = num(r[3]);
   MTLTextureDescriptor *x = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)num(g[@"format"]) width:num(g[@"width"]) height:num(g[@"height"]) mipmapped:NO];
   x.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
   if (getenv("LOOP_LINEAR") && x.pixelFormat == MTLPixelFormatBGRA8Unorm) { /* as a screen's buffer: the caller's pages, rows one after another */
      const NSUInteger row = (x.width * 4 + 255) & ~(NSUInteger)255, size = (row * x.height + 16383) & ~(NSUInteger)16383;
      void *pages = NULL;
      posix_memalign(&pages, 16384, size);
      x.storageMode = MTLStorageModeShared;
      s.target = [[dev newBufferWithBytesNoCopy:pages length:size options:MTLResourceStorageModeShared deallocator:nil] newTextureWithDescriptor:x offset:0 bytesPerRow:row];
   } else
      s.target = [dev newTextureWithDescriptor:x];
   s.back = [dev newBufferWithLength:s.w * 4 * s.h options:MTLResourceStorageModeShared];
   return s;
}

static id<MTLRenderPipelineState> between[2];
static id<MTLTexture> picture;
static bool churn;
static int fresh = 1000;

/* plain draws as Core Animation's around a piece of glass: n of them, changing nothing (alpha 0) */
static void others(id<MTLRenderCommandEncoder> e, Step *s, int n)
{
   [e setScissorRect:(MTLScissorRect){0, 0, s.target.width, s.target.height}];
   for (int i = 0; i < n; i++) {
      const float r[4] = {-1, -1, i % 5 - 1.5f, i % 3 - 0.5f};
      const __fp16 c[4] = {0, 0, 0, 0};
      [e setRenderPipelineState:between[i % 3 != 0]];
      [e setVertexBytes:r length:sizeof(r) atIndex:0];
      [e setFragmentBytes:c length:sizeof(c) atIndex:0];
      if (churn && i % 3 && i < fresh) { /* a texture of its own for each draw, let go at once */
         MTLTextureDescriptor *x = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:16 + i height:16 mipmapped:NO];
         id<MTLTexture> t = [e.device newTextureWithDescriptor:x];
         static const uint32_t px[256 * 16];
         [t replaceRegion:MTLRegionMake2D(0, 0, x.width, 16) mipmapLevel:0 withBytes:px bytesPerRow:x.width * 4];
         [e setFragmentTexture:t atIndex:0];
      } else
         [e setFragmentTexture:picture atIndex:0];
      [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
   }
}

static void draw(id<MTLCommandBuffer> cb, Step *s)
{
   MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
   rp.colorAttachments[0].texture = s.target, rp.colorAttachments[0].loadAction = MTLLoadActionClear, rp.colorAttachments[0].storeAction = MTLStoreActionStore;
   rp.colorAttachments[0].clearColor = MTLClearColorMake(0.25, 0.5, 0.75, 1);
   if (getenv("LOOP_LOAD")) { /* the draw in a pass of its own that keeps what is there */
      [[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
      rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
   }
   id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
   if (between[0]) {
      others(e, s, 20), [e endEncoding];
      rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
      e = [cb renderCommandEncoderWithDescriptor:rp];
      others(e, s, 1);
   }
   NSDictionary *c = s.cap, *g = c[@"draw"];
   NSArray *v = c[@"viewport"];
   if ([v isKindOfClass:[NSArray class]])
      [e setViewport:(MTLViewport){dnum(v[0]), dnum(v[1]), dnum(v[2]), dnum(v[3]), dnum(v[4]), dnum(v[5])}];
   [e setScissorRect:(MTLScissorRect){s.x, s.y, s.w, s.h}];
   [e setRenderPipelineState:s.pso];
   for (NSDictionary *b in c[@"buffers"]) {
      if (num(b[@"stage"]) == 1)
         [e setVertexBuffer:s.files[b[@"file"]] offset:num(b[@"offset"]) atIndex:num(b[@"index"])];
      else
         [e setFragmentBuffer:s.files[b[@"file"]] offset:num(b[@"offset"]) atIndex:num(b[@"index"])];
   }
   for (NSNumber *k in s.tex)
      if (k.intValue / 100 == 1) [e setVertexTexture:s.tex[k] atIndex:k.intValue % 100]; else [e setFragmentTexture:s.tex[k] atIndex:k.intValue % 100];
   for (NSNumber *k in s.smp)
      if (k.intValue / 100 == 1) [e setVertexSamplerState:s.smp[k] atIndex:k.intValue % 100]; else [e setFragmentSamplerState:s.smp[k] atIndex:k.intValue % 100];
   if ([g[@"kind"] isEqual:@"indexed"])
      [e drawIndexedPrimitives:num(g[@"primitive"]) indexCount:num(g[@"count"]) indexType:num(g[@"index_type"]) indexBuffer:s.files[g[@"index_file"]]
             indexBufferOffset:num(g[@"index_offset"]) instanceCount:MAX(1, num(g[@"instances"])) baseVertex:num(g[@"base_vertex"]) baseInstance:num(g[@"base_instance"])];
   else
      [e drawPrimitives:num(g[@"primitive"]) vertexStart:num(g[@"start"]) vertexCount:num(g[@"count"]) instanceCount:MAX(1, num(g[@"instances"])) baseInstance:num(g[@"base_instance"])];
   [e endEncoding];
   if (between[0]) {
      e = [cb renderCommandEncoderWithDescriptor:rp];
      others(e, s, 30), [e endEncoding];
   }
}

static void copyBack(id<MTLCommandBuffer> cb, NSArray<Step *> *all)
{
   id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
   for (Step *s in all)
      [b copyFromTexture:s.target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(s.x, s.y, 0) sourceSize:MTLSizeMake(s.w, s.h, 1)
                toBuffer:s.back destinationOffset:0 destinationBytesPerRow:s.w * 4 destinationBytesPerImage:s.w * 4 * s.h];
   [b endEncoding];
}

int main(int argc, char **argv)
{
   @autoreleasepool {
      if (argc < 4)
         return fprintf(stderr, "usage: relish-loop LIB_DIR FRAMES CAPTURE_DIR...\n"), 2;
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      NSMutableArray *libs = [NSMutableArray array];
      NSMutableArray<Step *> *all = [NSMutableArray array];
      for (NSString *f in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:@(argv[1]) error:nil])
         if ([f hasSuffix:@".metallib"]) {
            id<MTLLibrary> l = [dev newLibraryWithURL:[NSURL fileURLWithPath:[@(argv[1]) stringByAppendingPathComponent:f]] error:nil];
            if (l) [libs addObject:l];
         }
      for (int i = 3; i < argc; i++) {
         Step *s = load(dev, libs, @(argv[i]));
         if (s) [all addObject:s];
      }
      churn = getenv("LOOP_CHURN") != NULL;
      if (churn && atoi(getenv("LOOP_CHURN")) > 1) fresh = atoi(getenv("LOOP_CHURN"));
      if (getenv("LOOP_BETWEEN")) {
         NSError *e = nil;
         id<MTLLibrary> l = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(getenv("LOOP_BETWEEN"))] error:&e];
         MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
         d.vertexFunction = [l newFunctionWithName:@"loop_vert"];
         d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm, d.colorAttachments[0].blendingEnabled = YES;
         d.colorAttachments[0].destinationRGBBlendFactor = d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
         for (int i = 0; i < 2; i++) {
            d.fragmentFunction = [l newFunctionWithName:i ? @"loop_picture" : @"loop_fill"];
            if (!(between[i] = l ? [dev newRenderPipelineStateWithDescriptor:d error:&e] : nil))
               return printf("LOOP_BETWEEN: %s\n", e.localizedDescription.UTF8String ?: "?"), 1;
         }
         MTLTextureDescriptor *x = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:64 mipmapped:NO];
         picture = [dev newTextureWithDescriptor:x];
         uint32_t px[64 * 64];
         memset(px, 0x55, sizeof(px));
         [picture replaceRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 withBytes:px bytesPerRow:256];
      }
      id<MTLCommandQueue> q = [dev newCommandQueue];
      const int frames = atoi(argv[2]), rest = getenv("LOOP_REST") ? atoi(getenv("LOOP_REST")) : 0;
      const bool same = getenv("LOOP_ORDER") != NULL, copy = getenv("LOOP_COPY") != NULL;
      const int share = getenv("LOOP_SHARE") ? atoi(getenv("LOOP_SHARE")) : 0;
      for (int f = -1; f < frames; f++) @autoreleasepool {
         if (f < 0) { /* each alone */
            const bool was = churn;
            churn = false;
            for (Step *s in all) {
               id<MTLCommandBuffer> cb = [q commandBuffer];
               draw(cb, s), copyBack(cb, @[ s ]);
               [cb commit], [cb waitUntilCompleted];
               s.alone = [NSData dataWithBytes:s.back.contents length:s.back.length];
            }
            churn = was;
            continue;
         }
         if (rest) usleep((useconds_t)rest * 1000);
         if (copy)
            for (Step *s in all)
               for (NSString *n in s.files)
                  memcpy([s.files[n] contents], [s.bytes[n] bytes], [s.bytes[n] length]);
         if (share) { /* a command buffer a draw, all of them reading the same memory with other bytes in it each time, two or three in flight */
            static NSMutableArray<NSMutableDictionary *> *ring;
            if (!ring) {
               ring = [NSMutableArray array];
               for (int r = 0; r < share; r++) [ring addObject:[NSMutableDictionary dictionary]];
            }
            for (NSUInteger i = 0; i < all.count; i++) {
               Step *s = all[(i * 5 + (NSUInteger)f) % all.count];
               NSMutableDictionary *mine = ring[(f * all.count + i) % (NSUInteger)share], *own = s.files;
               for (NSString *n in own) {
                  if (!mine[n]) mine[n] = [dev newBufferWithLength:262144 options:MTLResourceStorageModeShared];
                  memcpy([mine[n] contents], [s.bytes[n] bytes], MIN(262144, [s.bytes[n] length]));
               }
               s.files = mine;
               id<MTLCommandBuffer> c = [q commandBuffer];
               draw(c, s), copyBack(c, @[ s ]);
               [c commit], [c waitUntilCompleted];
               s.files = own;
            }
         }
         id<MTLCommandBuffer> cb = [q commandBuffer];
         for (NSUInteger i = 0; i < all.count && !share; i++)
            draw(cb, all[(i + (same ? 0 : (NSUInteger)f)) % all.count]);
         if (!share) copyBack(cb, all);
         [cb commit], [cb waitUntilCompleted];
         for (Step *s in all) {
            const uint8_t *a = s.back.contents, *b = s.alone.bytes;
            NSUInteger off = 0, clear = 0, n = 0;
            for (NSUInteger k = 0; k + 4 <= s.alone.length; k += 4 * 7, n++) {
               off += abs(a[k] - b[k]) > 2 || abs(a[k + 1] - b[k + 1]) > 2 || abs(a[k + 2] - b[k + 2]) > 2;
               clear += abs(a[k] - 191) < 2 && abs(a[k + 1] - 128) < 2 && abs(a[k + 2] - 64) < 2;
            }
            const char was = off * 200 <= n ? '.' : clear * 100 >= n * 98 ? '0' : '?';
            if (was == '.') s.same++; else if (was == '0') s.empty++; else s.other++;
            if (getenv("LOOP_SHOW")) printf("%c%s", was, s == all.lastObject ? "\n" : "");
         }
      }
      for (Step *s in all) {
         const uint8_t *b = s.alone.bytes;
         NSUInteger clear = 0, n = 0;
         for (NSUInteger k = 0; k + 4 <= s.alone.length; k += 4, n++)
            clear += abs(b[k] - 191) < 2 && abs(b[k + 1] - 128) < 2 && abs(b[k + 2] - 64) < 2;
         printf("%5d as alone, %5d empty, %5d other | alone %3lu%% untouched | %s %lux%lu at %lu,%lu\n", s.same, s.empty, s.other, (unsigned long)(100 * clear / MAX(1, n)),
                [s.cap[@"pipeline"][@"fragment"] UTF8String], (unsigned long)s.w, (unsigned long)s.h, (unsigned long)s.x, (unsigned long)s.y);
      }
   }
   return 0;
}
