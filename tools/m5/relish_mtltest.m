/*
 * relish-mtltest: Metal the way an app uses it, on two drivers built from this one file (build-m5.sh):
 *   relish-mtltest    the system's Metal.framework and its installed plugin (today: metal2vulkan + Turnip)
 *   relish-mtlnative  UniXNU's Objective-C frontend (NativeBridgeMetalFrontend.mm, linked in) on relish-metal
 *                     (librelish_nmb.dylib beside it): native_bridge_metal_open() gives the MTLDevice; the system's
 *                     Metal discovery and its plugin are not involved
 *
 *   relish-mtltest kernels.metallib      relish-mtlnative kernels.metallib
 *
 * A textured quad over the left half of a cleared 64x48 BGRA target, a blit copy of a buffer, the completed handler,
 * and the target read back; then the same quad drawn into an IOSurface-backed texture (what CoreAnimation draws).
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <IOKit/IOKitLib.h>
#include <dlfcn.h>
#include <sys/stat.h>
#ifdef RELISH_NATIVE
#include "NativeBridgeMetalFrontend.h"

static void missing(const char *cls, const char *sel)
{
   printf("relish-mtltest: the frontend has no %s %s\n", cls, sel);
}

static id<MTLDevice> open_device(void)
{
   io_service_t s = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"));
   uint64_t registry = 0;
   if (s) {
      IORegistryEntryGetRegistryEntryID(s, &registry);
      IOObjectRelease(s);
   }
   mkdir("/tmp/relish-mtlnative-cache", 0700);
   return native_bridge_metal_open(NULL, "/tmp/relish-mtlnative-cache", registry, missing);
}
#else
static id<MTLDevice> open_device(void)
{
   return MTLCreateSystemDefaultDevice();
}
#endif

static int failures;

static void check(const char *name, NSUInteger good, NSUInteger total)
{
   printf("relish-mtltest: %-10s %lu/%lu %s\n", name, (unsigned long)good, (unsigned long)total, good == total ? "PASS" : "FAIL");
   failures += good != total;
}

int main(int argc, char **argv)
{
   @autoreleasepool {
      setvbuf(stdout, NULL, _IONBF, 0);
      if (argc < 2) {
         fprintf(stderr, "usage: relish-mtltest kernels.metallib\n");
         return 2;
      }
      NSDate *t0 = [NSDate date];
      id<MTLDevice> dev = open_device();
      if (!dev) {
         printf("relish-mtltest: no Metal device: FAIL\n");
         return 1;
      }
#ifdef RELISH_NATIVE
      const char *driver = "UniXNU frontend on relish-metal";
#else
      const char *driver = "system Metal";
#endif
      printf("relish-mtltest: device %s (%.1f ms), %s\n", dev.name.UTF8String, -t0.timeIntervalSinceNow * 1e3, driver);
#ifdef RELISH_NATIVE
      /* for tools/symbolize-profile.sh: the profiler knows only the executable's own address */
      Dl_info info;
      if (dladdr(dlsym(RTLD_DEFAULT, "nmb_device_open"), &info))
         printf("relish-mtltest: image %s at %p\n", info.dli_fname, info.dli_fbase);
#endif
      const int loops = argc > 2 ? atoi(argv[2]) : 200;
      const int per = argc > 3 ? atoi(argv[3]) : 1;   /* draws per command buffer in the timed loop */
      NSError *err = nil;
      NSData *bytes = [NSData dataWithContentsOfFile:@(argv[1])];
      dispatch_data_t data = bytes ? dispatch_data_create(bytes.bytes, bytes.length, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT) : nil;
      id<MTLLibrary> lib = data ? [dev newLibraryWithData:data error:&err] : nil;
      if (!lib) {
         printf("relish-mtltest: library: %s: FAIL\n", err.description.UTF8String ?: "no file");
         return 1;
      }
      MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
      pd.vertexFunction = [lib newFunctionWithName:@"quad_vs"];
      pd.fragmentFunction = [lib newFunctionWithName:@"tex_fs"];
      pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
      id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
      if (!pso) {
         printf("relish-mtltest: pipeline: %s: FAIL\n", err.description.UTF8String);
         return 1;
      }
      const NSUInteger w = 64, h = 48;
      MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
      td.usage = MTLTextureUsageShaderRead;
      id<MTLTexture> src = [dev newTextureWithDescriptor:td];
      td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
      id<MTLTexture> dst = [dev newTextureWithDescriptor:td];
      NSMutableData *texels = [NSMutableData dataWithLength:w * h * 4];
      uint32_t *tp = (uint32_t *)texels.mutableBytes;
      for (NSUInteger i = 0; i < w * h; i++)
         tp[i] = ((uint32_t)i * 2654435761u) | 0xff000000u;
      [src replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:tp bytesPerRow:w * 4];
      id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
      id<MTLCommandQueue> q = [dev newCommandQueue];

      /* blocks cannot capture arrays: the vertex data lives in NSData */
      static const float quadv[6][4] = {{-1, -1, 0, 1}, {0, -1, 0, 1}, {-1, 1, 0, 1}, {-1, 1, 0, 1}, {0, -1, 0, 1}, {0, 1, 0, 1}};
      NSData *quad = [NSData dataWithBytes:quadv length:sizeof quadv];
      NSMutableData *col = [NSMutableData dataWithLength:sizeof quadv];
      for (int i = 0; i < 24; i++)
         ((float *)col.mutableBytes)[i] = 1;
      void (^draws)(id<MTLCommandBuffer>, id<MTLTexture>, int) = ^(id<MTLCommandBuffer> cb, id<MTLTexture> target, int n) {
         MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
         rp.colorAttachments[0].texture = target;
         rp.colorAttachments[0].loadAction = MTLLoadActionClear;
         rp.colorAttachments[0].storeAction = MTLStoreActionStore;
         rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 1, 1);
         id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
         [e setRenderPipelineState:pso];
         [e setVertexBytes:quad.bytes length:quad.length atIndex:0];
         [e setVertexBytes:col.bytes length:col.length atIndex:1];
         [e setFragmentTexture:src atIndex:0];
         [e setFragmentSamplerState:smp atIndex:0];
         for (int i = 0; i < n; i++) {
            if (i) /* as a UI does: new vertex bytes for each draw */
               [e setVertexBytes:quad.bytes length:quad.length atIndex:0];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
         }
         [e endEncoding];
      };
      void (^draw)(id<MTLCommandBuffer>, id<MTLTexture>) = ^(id<MTLCommandBuffer> cb, id<MTLTexture> target) {
         draws(cb, target, 1);
      };
      NSUInteger (^compare)(const uint8_t *, NSUInteger) = ^NSUInteger(const uint8_t *back, NSUInteger row) {
         NSUInteger good = 0, said = 0;
         for (NSUInteger y = 0; y < h; y++)
            for (NSUInteger x = 0; x < w; x++) {
               uint32_t got, want = x < w / 2 ? tp[y * w + x] : 0xff0000ffu; /* blue: bytes B=255 G=0 R=0 A=255 */
               memcpy(&got, back + y * row + x * 4, 4);
               if (got == want)
                  good++;
               else if (said++ < 3)
                  printf("relish-mtltest:   (%lu,%lu) = %08x, want %08x\n", (unsigned long)x, (unsigned long)y, got, want);
            }
         return good;
      };

      // 1. draw + blit in one command buffer, completed handler, read back
      id<MTLBuffer> b1 = [dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b2 = [dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
      for (uint32_t i = 0; i < 4096; i++)
         ((uint32_t *)b1.contents)[i] = i * 3 + 1;
      __block int done = 0;
      NSDate *t1 = [NSDate date];
      id<MTLCommandBuffer> cb = [q commandBuffer];
      draw(cb, dst);
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      [blit copyFromBuffer:b1 sourceOffset:0 toBuffer:b2 destinationOffset:0 size:16384];
      [blit endEncoding];
      [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
         (void)c;
         __atomic_store_n(&done, 1, __ATOMIC_SEQ_CST);
      }];
      [cb commit];
      [cb waitUntilCompleted];
      printf("relish-mtltest: command buffer status %lu, %.2f ms%s%s\n", (unsigned long)cb.status, -t1.timeIntervalSinceNow * 1e3,
             cb.error ? ": " : "", cb.error ? cb.error.description.UTF8String : "");
      for (int i = 0; i < 1000 && !__atomic_load_n(&done, __ATOMIC_SEQ_CST); i++)
         usleep(1000);
      NSMutableData *back = [NSMutableData dataWithLength:w * h * 4];
      [dst getBytes:back.mutableBytes bytesPerRow:w * 4 fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
      check("draw", compare((const uint8_t *)back.bytes, w * 4), w * h);
      check("blit", memcmp(b1.contents, b2.contents, 16384) == 0, 1);
      check("completed", __atomic_load_n(&done, __ATOMIC_SEQ_CST), 1);

      // 2. the same quad into an IOSurface-backed texture, read through the surface
      IOSurfaceRef sf = IOSurfaceCreate((__bridge CFDictionaryRef) @{
         (id)kIOSurfaceWidth : @(w), (id)kIOSurfaceHeight : @(h), (id)kIOSurfaceBytesPerElement : @4,
         (id)kIOSurfacePixelFormat : @(0x42475241) /* 'BGRA' */
      });
      id<MTLTexture> st = sf ? [dev newTextureWithDescriptor:td iosurface:sf plane:0] : nil;
      if (!st) {
         check("surface", 0, 1);
      } else {
         id<MTLCommandBuffer> c2 = [q commandBuffer];
         draw(c2, st);
         [c2 commit];
         [c2 waitUntilCompleted];
         IOSurfaceLock(sf, kIOSurfaceLockReadOnly, NULL);
         NSUInteger good = compare((const uint8_t *)IOSurfaceGetBaseAddress(sf), IOSurfaceGetBytesPerRow(sf));
         IOSurfaceUnlock(sf, kIOSurfaceLockReadOnly, NULL);
         check("surface", good, w * h);
      }
      if (sf)
         CFRelease(sf);

      // 3. a frame loop: 200 small command buffers, as a UI would commit them
      NSDate *t2 = [NSDate date];
      for (int i = 0; i < loops; i++) {
         id<MTLCommandBuffer> c3 = [q commandBuffer];
         draws(c3, dst, per);
         [c3 commit];
         if (i == loops - 1)
            [c3 waitUntilCompleted];
      }
      const double us = -t2.timeIntervalSinceNow * 1e6 / loops;
      printf("relish-mtltest: %d command buffers of %d draws: %.1f us each, %.2f us a draw (CPU + GPU)\n", loops, per, us, us / per);
      printf("relish-mtltest: %s\n", failures ? "FAIL" : "PASS");
      return failures != 0;
   }
}
