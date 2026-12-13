/*
 * relish-replay: one captured draw (relish-metal's /var/local/relish-nmb-capture, nmb.rs "capture"), drawn again
 * through the real Metal API on whichever driver this process gets, to compare the drivers on exactly the same input:
 *
 *   RELISH_METAL=1 relish-replay CAPTURE_DIR LIB_DIR OUT     relish-metal (the plugin's native driver)
 *   RELISH_METAL=0 relish-replay CAPTURE_DIR LIB_DIR OUT     the stock driver (metal2vulkan + Turnip)
 *
 * CAPTURE_DIR holds capture.json and its .bin files; LIB_DIR the relish-lib-HASH.metallib it names. The draw goes into
 * a cleared target of the captured format and size (clear color 0.25 0.5 0.75 1 unless --clear R,G,B,A), with the
 * captured pipeline, bindings, viewport, scissor, raster state and blend color. OUT.raw is the target as read back,
 * OUT.ppm an 8-bit RGB picture of it; a line of statistics says how much of it the draw changed and how much is black.
 * Options for narrowing a difference down: --no-texture STAGE:INDEX, --no-buffer STAGE:INDEX (left unbound),
 * --zero-buffer STAGE:INDEX (bound, all zero), --full-scissor. Re-runnable: nothing is kept between runs.
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static NSUInteger num(id o)
{
   return [o isKindOfClass:[NSNumber class]] ? [o unsignedIntegerValue] : 0;
}

static double dnum(id o)
{
   return [o isKindOfClass:[NSNumber class]] ? [o doubleValue] : 0;
}

static NSString *key(id stage, id index)
{
   return [NSString stringWithFormat:@"%lu:%lu", (unsigned long)num(stage), (unsigned long)num(index)];
}

static id<MTLLibrary> library(id<MTLDevice> dev, NSString *dir, id name, NSMutableDictionary *cache)
{
   if (![name isKindOfClass:[NSString class]])
      return nil;
   if (cache[name])
      return cache[name];
   NSError *e = nil;
   NSString *path = [dir stringByAppendingPathComponent:name];
   id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:&e];
   if (!lib) {
      printf("relish-replay: library %s: %s\n", path.UTF8String, e.localizedDescription.UTF8String ?: "?");
      return nil;
   }
   cache[name] = lib;
   return lib;
}

/* A capture made while relish-nmb-dump-libs was off names no library file (WindowServer loads its libraries at boot):
 * the first relish-lib-*.metallib in DIR that has the function, each library loaded once */
static id<MTLLibrary> library_with(id<MTLDevice> dev, NSString *dir, id fname, NSMutableDictionary *cache)
{
   if (![fname isKindOfClass:[NSString class]])
      return nil;
   NSArray *files = [[[NSFileManager defaultManager] contentsOfDirectoryAtPath:dir error:nil]
      sortedArrayUsingSelector:@selector(compare:)];
   for (NSString *f in files) {
      if (![f hasPrefix:@"relish-lib-"] || ![f hasSuffix:@".metallib"])
         continue;
      id<MTLLibrary> lib = library(dev, dir, f, cache);
      if (lib && [lib.functionNames containsObject:fname])
         return lib;
   }
   printf("relish-replay: no library in %s has %s\n", dir.UTF8String, [fname UTF8String]);
   return nil;
}

static id<MTLFunction> function(id<MTLLibrary> lib, id name, NSArray *constants)
{
   if (!lib || ![name isKindOfClass:[NSString class]])
      return nil;
   if (constants.count == 0)
      return [lib newFunctionWithName:name];
   MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
   for (NSDictionary *c in constants) {
      NSData *d = hexData(c[@"hex"]);
      MTLDataType ty = (MTLDataType)num(c[@"type"]);
      if ([c[@"name"] isKindOfClass:[NSString class]])
         [cv setConstantValue:d.bytes type:ty withName:c[@"name"]];
      else
         [cv setConstantValue:d.bytes type:ty atIndex:num(c[@"index"])];
   }
   NSError *e = nil;
   id<MTLFunction> f = [lib newFunctionWithName:name constantValues:cv error:&e];
   if (!f)
      printf("relish-replay: function %s: %s\n", [name UTF8String], e.localizedDescription.UTF8String ?: "?");
   return f;
}

static NSUInteger bytes_per_pixel(NSUInteger format)
{
   switch (format) {
   case 1: case 10: case 11: case 12: case 13: case 14: return 1;
   case 20: case 22: case 23: case 24: case 25: case 30: case 31: case 32: case 33: case 34: case 40: case 43: return 2;
   case 103: case 104: case 105: case 110: case 112: case 113: case 114: case 115: return 8;
   case 123: case 124: case 125: return 16;
   default: return 4;
   }
}

static float half_to_float(uint16_t h)
{
   uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
   float v;
   if (e == 0)
      v = ldexpf((float)m, -24);
   else if (e == 31)
      v = m ? NAN : INFINITY;
   else
      v = ldexpf((float)(m | 0x400), (int)e - 25);
   return s ? -v : v;
}

/* one pixel of the target as 0..1 RGBA */
static void pixel(NSUInteger format, const uint8_t *p, float out[4])
{
   switch (format) {
   case 80: case 81: /* BGRA8 */
      out[0] = p[2] / 255.f, out[1] = p[1] / 255.f, out[2] = p[0] / 255.f, out[3] = p[3] / 255.f;
      return;
   case 115: { /* RGBA16F */
      const uint16_t *h = (const uint16_t *)p;
      for (int i = 0; i < 4; i++)
         out[i] = half_to_float(h[i]);
      return;
   }
   case 125: /* RGBA32F */
      memcpy(out, p, 16);
      return;
   case 90: { /* RGB10A2 */
      uint32_t v;
      memcpy(&v, p, 4);
      out[0] = (v & 1023) / 1023.f, out[1] = ((v >> 10) & 1023) / 1023.f, out[2] = ((v >> 20) & 1023) / 1023.f;
      out[3] = (v >> 30) / 3.f;
      return;
   }
   default: /* RGBA8 and the rest read as RGBA8 */
      out[0] = p[0] / 255.f, out[1] = p[1] / 255.f, out[2] = p[2] / 255.f, out[3] = p[3] / 255.f;
      return;
   }
}

int main(int argc, char **argv)
{
   @autoreleasepool {
      setvbuf(stdout, NULL, _IONBF, 0);
      if (argc < 4) {
         fprintf(stderr, "usage: [RELISH_METAL=1|0] relish-replay CAPTURE_DIR LIB_DIR OUT [--clear R,G,B,A] "
                         "[--no-texture S:I] [--no-buffer S:I] [--zero-buffer S:I] [--full-scissor] [--as-bgra S:I] [--nearest] "
                         "[--halve-texture S:I] [--repeat N] [--gpu-check] [--load-pattern] [--linear-target] [--compare OTHER.raw]\n");
         return 2;
      }
      NSString *dir = @(argv[1]), *libdir = @(argv[2]), *out = @(argv[3]);
      double clear[4] = {0.25, 0.5, 0.75, 1};
      NSMutableSet *noTex = [NSMutableSet set], *noBuf = [NSMutableSet set], *zeroBuf = [NSMutableSet set];
      NSMutableSet *asBgra = [NSMutableSet set], *halve = [NSMutableSet set];
      bool fullScissor = false, nearest = false, gpuCheck = false, loadPattern = false, linearTarget = false;
      int repeat = 1;
      NSString *compare = nil;
      for (int i = 4; i < argc; i++) {
         if (!strcmp(argv[i], "--clear") && i + 1 < argc)
            sscanf(argv[++i], "%lf,%lf,%lf,%lf", &clear[0], &clear[1], &clear[2], &clear[3]);
         else if (!strcmp(argv[i], "--no-texture") && i + 1 < argc)
            [noTex addObject:@(argv[++i])];
         else if (!strcmp(argv[i], "--no-buffer") && i + 1 < argc)
            [noBuf addObject:@(argv[++i])];
         else if (!strcmp(argv[i], "--zero-buffer") && i + 1 < argc)
            [zeroBuf addObject:@(argv[++i])];
         else if (!strcmp(argv[i], "--repeat") && i + 1 < argc)
            repeat = MAX(1, atoi(argv[++i]));
         else if (!strcmp(argv[i], "--compare") && i + 1 < argc)
            compare = @(argv[++i]);
         else if (!strcmp(argv[i], "--load-pattern"))
            loadPattern = true;
         else if (!strcmp(argv[i], "--linear-target"))
            linearTarget = true;
         else if (!strcmp(argv[i], "--gpu-check"))
            gpuCheck = true;
         else if (!strcmp(argv[i], "--nearest"))
            nearest = true;
         else if (!strcmp(argv[i], "--halve-texture") && i + 1 < argc)
            [halve addObject:@(argv[++i])];
         else if (!strcmp(argv[i], "--as-bgra") && i + 1 < argc)
            [asBgra addObject:@(argv[++i])];
         else if (!strcmp(argv[i], "--full-scissor"))
            fullScissor = true;
      }

      NSData *json = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"capture.json"]];
      NSDictionary *cap = json ? [NSJSONSerialization JSONObjectWithData:json options:0 error:nil] : nil;
      if (![cap isKindOfClass:[NSDictionary class]]) {
         printf("relish-replay: no readable %s/capture.json\n", dir.UTF8String);
         return 1;
      }
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      if (!dev) {
         printf("relish-replay: no Metal device\n");
         return 1;
      }
      const char *driver = getenv("RELISH_METAL");
      printf("relish-replay: %s on %s (RELISH_METAL=%s)\n", [cap[@"label"] UTF8String] ?: "?", dev.name.UTF8String,
             driver ? driver : "unset");

      /* the pipeline */
      NSDictionary *p = cap[@"pipeline"];
      NSMutableDictionary *libs = [NSMutableDictionary dictionary];
      id<MTLLibrary> vl = library(dev, libdir, p[@"library"], libs) ?: library_with(dev, libdir, p[@"vertex"], libs);
      id<MTLLibrary> fl = library(dev, libdir, p[@"fragment_library"], libs) ?: library_with(dev, libdir, p[@"fragment"], libs);
      id<MTLFunction> vf = function(vl, p[@"vertex"], p[@"vertex_constants"]);
      id<MTLFunction> ff = function(fl, p[@"fragment"], p[@"fragment_constants"]);
      if (!vf) {
         printf("relish-replay: no vertex function %s\n", [p[@"vertex"] description].UTF8String);
         return 1;
      }
      MTLRenderPipelineDescriptor *rd = [MTLRenderPipelineDescriptor new];
      rd.vertexFunction = vf;
      rd.fragmentFunction = ff;
      for (NSDictionary *c in p[@"colors"]) {
         MTLRenderPipelineColorAttachmentDescriptor *a = rd.colorAttachments[num(c[@"index"])];
         a.pixelFormat = (MTLPixelFormat)num(c[@"format"]);
         a.writeMask = (MTLColorWriteMask)num(c[@"write_mask"]);
         a.blendingEnabled = num(c[@"blending"]) != 0;
         a.sourceRGBBlendFactor = (MTLBlendFactor)num(c[@"src_rgb"]);
         a.destinationRGBBlendFactor = (MTLBlendFactor)num(c[@"dst_rgb"]);
         a.rgbBlendOperation = (MTLBlendOperation)num(c[@"rgb_op"]);
         a.sourceAlphaBlendFactor = (MTLBlendFactor)num(c[@"src_a"]);
         a.destinationAlphaBlendFactor = (MTLBlendFactor)num(c[@"dst_a"]);
         a.alphaBlendOperation = (MTLBlendOperation)num(c[@"a_op"]);
      }
      rd.depthAttachmentPixelFormat = (MTLPixelFormat)num(p[@"depth_format"]);
      rd.stencilAttachmentPixelFormat = (MTLPixelFormat)num(p[@"stencil_format"]);
      rd.rasterSampleCount = MAX(1, num(p[@"samples"]));
      rd.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)num(p[@"topology"]);
      if (num(p[@"vertex_inputs"])) {
         MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
         for (NSDictionary *a in p[@"attributes"]) {
            MTLVertexAttributeDescriptor *x = vd.attributes[num(a[@"index"])];
            x.format = (MTLVertexFormat)num(a[@"format"]);
            x.offset = num(a[@"offset"]);
            x.bufferIndex = num(a[@"buffer"]);
         }
         for (NSDictionary *l in p[@"layouts"]) {
            MTLVertexBufferLayoutDescriptor *x = vd.layouts[num(l[@"index"])];
            x.stride = num(l[@"stride"]);
            x.stepFunction = (MTLVertexStepFunction)num(l[@"step_function"]);
            x.stepRate = MAX(1, num(l[@"step_rate"]));
         }
         rd.vertexDescriptor = vd;
      }
      NSError *e = nil;
      id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:rd error:&e];
      if (!pso) {
         printf("relish-replay: pipeline: %s\n", e.localizedDescription.UTF8String ?: "?");
         return 1;
      }

      /* the target */
      NSDictionary *t = cap[@"target"];
      NSUInteger fmt = num(t[@"format"]), w = MAX(1, num(t[@"width"])), h = MAX(1, num(t[@"height"]));
      if (!fmt)
         fmt = 80;
      MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)fmt width:w
                                                                                   height:h mipmapped:NO];
      td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
      td.storageMode = MTLStorageModePrivate;
      /* --linear-target: the target is a texture over a shared buffer (rows 256-byte aligned), as WindowServer's
       * IOSurface framebuffers are; --load-pattern: it starts as a known pattern and the pass loads it (Load, not
       * Clear), so a tile restore and resolve that lose or move texels show where nothing was drawn */
      NSUInteger tbpp = 0;
      switch (fmt) { case 70: case 71: case 80: case 81: case 90: case 94: tbpp = 4; break; case 115: tbpp = 8; break; default: break; }
      NSUInteger tpitch = (w * MAX(tbpp, 1) + 255) & ~(NSUInteger)255;
      id<MTLBuffer> tbuf = nil;
      id<MTLTexture> target = nil;
      if (linearTarget && tbpp) {
         tbuf = [dev newBufferWithLength:tpitch * h options:MTLResourceStorageModeShared];
         td.storageMode = MTLStorageModeShared;
         target = [tbuf newTextureWithDescriptor:td offset:0 bytesPerRow:tpitch];
      }
      if (!target) {
         if (loadPattern)
            td.storageMode = MTLStorageModeShared; /* replaceRegion needs CPU-visible storage */
         target = [dev newTextureWithDescriptor:td];
      }
      NSMutableData *pattern = nil;
      if (loadPattern && tbpp) {
         pattern = [NSMutableData dataWithLength:tpitch * h];
         uint8_t *pp = pattern.mutableBytes;
         for (NSUInteger y = 0; y < h; y++)
            for (NSUInteger x = 0; x < w; x++) {
               uint8_t *q = pp + y * tpitch + x * tbpp;
               if (tbpp == 4) {
                  q[0] = (uint8_t)(x * 7); q[1] = (uint8_t)(y * 5); q[2] = (uint8_t)((x ^ y) * 3); q[3] = 255;
               } else {
                  uint16_t hv[4] = {(uint16_t)(0x3000 + (x & 0x3ff)), (uint16_t)(0x3000 + (y & 0x3ff)), (uint16_t)(0x3400 + ((x ^ y) & 0x3ff)), 0x3c00};
                  memcpy(q, hv, 8);
               }
            }
         if (tbuf)
            memcpy(tbuf.contents, pattern.bytes, pattern.length);
         else
            [target replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:pattern.bytes bytesPerRow:tpitch];
         printf("relish-replay: target %s, loaded from a pattern\n", tbuf ? "over a buffer" : "a texture");
      }

      /* the resources */
      NSMutableDictionary *bufs = [NSMutableDictionary dictionary];
      id<MTLBuffer> (^bufferFor)(NSString *) = ^id<MTLBuffer>(NSString *file) {
         if (bufs[file])
            return bufs[file];
         NSData *d = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:file]];
         if (!d.length)
            return (id<MTLBuffer>)nil;
         // The stock driver (metal2vulkan) has refused newBufferWithBytes here, so fall back step by step and say
         // which way worked: plain bytes, then an empty buffer filled through contents, page-rounded, then managed.
         id<MTLBuffer> b = [dev newBufferWithBytes:d.bytes length:d.length options:MTLResourceStorageModeShared];
         const char *how = "newBufferWithBytes shared";
         NSUInteger page = (d.length + 16383) & ~(NSUInteger)16383;
         struct { NSUInteger len; MTLResourceOptions opt; const char *name; } tries[] = {
            {d.length, MTLResourceStorageModeShared, "newBufferWithLength shared + copy"},
            {page, MTLResourceStorageModeShared, "newBufferWithLength shared page-rounded + copy"},
            {d.length, MTLResourceCPUCacheModeWriteCombined, "newBufferWithLength write-combined + copy"},
         };
         for (size_t i = 0; !b && i < sizeof(tries) / sizeof(tries[0]); i++) {
            b = [dev newBufferWithLength:tries[i].len options:tries[i].opt];
            if (b && !b.contents)
               b = nil;
            if (b) {
               memcpy(b.contents, d.bytes, d.length);
               how = tries[i].name;
            }
         }
         if (!b)
            printf("relish-replay: %s (%lu bytes): every buffer creation failed\n", file.UTF8String,
                   (unsigned long)d.length);
         else if (strcmp(how, "newBufferWithBytes shared"))
            printf("relish-replay: %s (%lu bytes): %s\n", file.UTF8String, (unsigned long)d.length, how);
         if (b)
            bufs[file] = b;
         return b;
      };

      NSMutableDictionary *texCache = [NSMutableDictionary dictionary], *texFiles = [NSMutableDictionary dictionary];
      id<MTLCommandQueue> q = [dev newCommandQueue];
      id<MTLCommandBuffer> cb = [q commandBuffer];
      MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
      pass.colorAttachments[0].texture = target;
      pass.colorAttachments[0].loadAction = pattern ? MTLLoadActionLoad : MTLLoadActionClear;
      pass.colorAttachments[0].storeAction = MTLStoreActionStore;
      pass.colorAttachments[0].clearColor = MTLClearColorMake(clear[0], clear[1], clear[2], clear[3]);
      /* every other attachment the pipeline declares (RenderBox's pipelines write 2-3 colors and a depth-stencil):
       * Metal, and the stock driver, refuse a draw whose pass lacks one ("AttachmentFormats"), so each gets a cleared
       * texture of its format and the target's size; only color 0 is read back */
      for (NSDictionary *c in p[@"colors"]) {
         NSUInteger ci = num(c[@"index"]), cf = num(c[@"format"]);
         if (ci == 0 || !cf || ci >= 8)
            continue;
         MTLTextureDescriptor *xd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)cf width:w
                                                                                       height:h mipmapped:NO];
         xd.usage = MTLTextureUsageRenderTarget;
         xd.storageMode = MTLStorageModePrivate;
         pass.colorAttachments[ci].texture = [dev newTextureWithDescriptor:xd];
         pass.colorAttachments[ci].loadAction = MTLLoadActionClear;
         pass.colorAttachments[ci].storeAction = MTLStoreActionDontCare;
         pass.colorAttachments[ci].clearColor = MTLClearColorMake(0, 0, 0, 0);
      }
      NSUInteger dfmt = num(p[@"depth_format"]), sfmt = num(p[@"stencil_format"]);
      if (dfmt || sfmt) {
         NSUInteger zf = dfmt ? dfmt : sfmt;
         MTLTextureDescriptor *zd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)zf width:w
                                                                                       height:h mipmapped:NO];
         zd.usage = MTLTextureUsageRenderTarget;
         zd.storageMode = MTLStorageModePrivate;
         id<MTLTexture> z = [dev newTextureWithDescriptor:zd];
         if (dfmt) {
            pass.depthAttachment.texture = z;
            pass.depthAttachment.loadAction = MTLLoadActionClear;
            pass.depthAttachment.storeAction = MTLStoreActionDontCare;
            pass.depthAttachment.clearDepth = 1.0;
         }
         if (sfmt) {
            pass.stencilAttachment.texture = z;
            pass.stencilAttachment.loadAction = MTLLoadActionClear;
            pass.stencilAttachment.storeAction = MTLStoreActionDontCare;
            pass.stencilAttachment.clearStencil = 0;
         }
      }
      id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
      __block NSUInteger nt = 0;
      void (^encodeDraw)(id<MTLRenderCommandEncoder>) = ^(id<MTLRenderCommandEncoder> enc) {
      [enc setRenderPipelineState:pso];
      NSArray *v = cap[@"viewport"];
      if ([v isKindOfClass:[NSArray class]] && v.count == 6)
         [enc setViewport:(MTLViewport){dnum(v[0]), dnum(v[1]), dnum(v[2]), dnum(v[3]), dnum(v[4]), dnum(v[5])}];
      NSArray *s = cap[@"scissor"];
      if (!fullScissor && [s isKindOfClass:[NSArray class]] && s.count == 4) {
         NSUInteger x = MIN(num(s[0]), w - 1), y = MIN(num(s[1]), h - 1);
         [enc setScissorRect:(MTLScissorRect){x, y, MIN(num(s[2]), w - x), MIN(num(s[3]), h - y)}];
      }
      NSDictionary *r = cap[@"raster"];
      if ([r isKindOfClass:[NSDictionary class]]) {
         [enc setCullMode:(MTLCullMode)num(r[@"cull"])];
         [enc setFrontFacingWinding:(MTLWinding)num(r[@"winding"])];
         [enc setTriangleFillMode:[r[@"lines"] boolValue] ? MTLTriangleFillModeLines : MTLTriangleFillModeFill];
      }
      NSArray *bc = cap[@"blend_color"];
      if ([bc isKindOfClass:[NSArray class]] && bc.count == 4)
         [enc setBlendColorRed:dnum(bc[0]) green:dnum(bc[1]) blue:dnum(bc[2]) alpha:dnum(bc[3])];

      for (NSDictionary *b in cap[@"buffers"]) {
         NSString *k = key(b[@"stage"], b[@"index"]);
         if ([noBuf containsObject:k])
            continue;
         id<MTLBuffer> buf = bufferFor(b[@"file"]);
         if ([zeroBuf containsObject:k] && buf)
            buf = [dev newBufferWithLength:buf.length options:MTLResourceStorageModeShared];
         if (!buf) {
            printf("relish-replay: buffer %s missing\n", k.UTF8String);
            continue;
         }
         if (num(b[@"stage"]) == 1)
            [enc setVertexBuffer:buf offset:num(b[@"offset"]) atIndex:num(b[@"index"])];
         else
            [enc setFragmentBuffer:buf offset:num(b[@"offset"]) atIndex:num(b[@"index"])];
      }
      for (NSDictionary *b in cap[@"bytes"]) {
         NSString *k = key(b[@"stage"], b[@"index"]);
         if ([noBuf containsObject:k])
            continue;
         NSData *d = hexData(b[@"hex"]);
         if ([zeroBuf containsObject:k])
            d = [NSMutableData dataWithLength:d.length];
         if (num(b[@"stage"]) == 1)
            [enc setVertexBytes:d.bytes length:d.length atIndex:num(b[@"index"])];
         else
            [enc setFragmentBytes:d.bytes length:d.length atIndex:num(b[@"index"])];
      }
      nt = 0;
      for (NSDictionary *x in cap[@"textures"]) {
         NSString *k = key(x[@"stage"], x[@"index"]);
         if ([noTex containsObject:k])
            continue;
         if (texCache[k]) {
            if (num(x[@"stage"]) == 1)
               [enc setVertexTexture:texCache[k] atIndex:num(x[@"index"])];
            else
               [enc setFragmentTexture:texCache[k] atIndex:num(x[@"index"])];
            nt++;
            continue;
         }
         MTLTextureDescriptor *d = [MTLTextureDescriptor new];
         d.textureType = (MTLTextureType)num(x[@"type"]);
         d.pixelFormat = (MTLPixelFormat)num(x[@"format"]);
         d.width = MAX(1, num(x[@"width"]));
         d.height = MAX(1, num(x[@"height"]));
         d.depth = MAX(1, num(x[@"depth"]));
         d.arrayLength = MAX(1, num(x[@"array_length"]));
         d.mipmapLevelCount = MAX(1, num(x[@"levels"]));
         d.sampleCount = MAX(1, num(x[@"samples"]));
         d.usage = MTLTextureUsageShaderRead;
         // --as-bgra: an R8 or RG8 texture is remade as BGRA8 holding the same values (R, G, 0, 1 when sampled), so
         // the shader sees identical data through a different texture format.
         NSUInteger srcFormat = d.pixelFormat;
         bool widen = [asBgra containsObject:k] && (srcFormat == MTLPixelFormatR8Unorm || srcFormat == MTLPixelFormatRG8Unorm);
         if (widen) {
            d.pixelFormat = MTLPixelFormatBGRA8Unorm;
            printf("relish-replay: texture %s format %lu remade as BGRA8\n", k.UTF8String, (unsigned long)srcFormat);
         }
         // --halve-texture: a one-level 2D 4-byte texture is remade at half width and height (2x2 box average), so a
         // layout bug that depends on the texture's size shows up as a change in the picture.
         bool half = [halve containsObject:k] && d.textureType == MTLTextureType2D && d.mipmapLevelCount == 1 &&
                     bytes_per_pixel(d.pixelFormat) == 4 && d.width >= 2 && d.height >= 2 && !widen;
         NSUInteger fullW = d.width;
         if (half) {
            d.width /= 2, d.height /= 2;
            printf("relish-replay: texture %s halved to %lux%lu\n", k.UTF8String, (unsigned long)d.width,
                   (unsigned long)d.height);
         }
         id<MTLTexture> tex = [dev newTextureWithDescriptor:d];
         if (!tex) {
            printf("relish-replay: texture %s (type %lu format %lu %lux%lux%lu) could not be made\n", k.UTF8String,
                   (unsigned long)d.textureType, (unsigned long)d.pixelFormat, (unsigned long)d.width,
                   (unsigned long)d.height, (unsigned long)d.depth);
            continue;
         }
         for (NSDictionary *f in x[@"files"]) {
            NSData *data = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:f[@"file"]]];
            NSUInteger l = num(f[@"level"]);
            NSUInteger tw = MAX(1, d.width >> l), th = MAX(1, d.height >> l);
            NSUInteger tdp = d.textureType == MTLTextureType3D ? MAX(1, d.depth >> l) : 1;
            NSUInteger bpr = num(f[@"bytes_per_row"]), bpi = num(f[@"bytes_per_image"]);
            if (widen && data.length) {
               NSUInteger sb = srcFormat == MTLPixelFormatRG8Unorm ? 2 : 1, rows = data.length / MAX(1, bpr);
               NSMutableData *w = [NSMutableData dataWithLength:tw * 4 * rows];
               const uint8_t *sp = data.bytes;
               uint8_t *wp = w.mutableBytes;
               for (NSUInteger y = 0; y < rows; y++)
                  for (NSUInteger x = 0; x < tw && x * sb < bpr; x++) {
                     const uint8_t *q = sp + y * bpr + x * sb;
                     uint8_t *o = wp + (y * tw + x) * 4;
                     o[0] = 0, o[1] = sb == 2 ? q[1] : 0, o[2] = q[0], o[3] = 255;
                  }
               data = w;
               bpi = bpi / MAX(1, bpr) * tw * 4;
               bpr = tw * 4;
            }
            if (half && data.length) {
               NSMutableData *hd = [NSMutableData dataWithLength:tw * th * 4];
               const uint8_t *sp = data.bytes;
               uint8_t *hp = hd.mutableBytes;
               for (NSUInteger y = 0; y < th; y++)
                  for (NSUInteger x = 0; x < tw; x++)
                     for (int c = 0; c < 4; c++) {
                        const uint8_t *a = sp + (2 * y) * bpr + (2 * x) * 4 + c;
                        hp[(y * tw + x) * 4 + c] = (uint8_t)((a[0] + a[4] + a[bpr] + a[bpr + 4] + 2) / 4);
                     }
               data = hd;
               bpr = tw * 4, bpi = tw * th * 4;
               (void)fullW;
            }
            if (data.length)
               [tex replaceRegion:MTLRegionMake3D(0, 0, 0, tw, th, tdp) mipmapLevel:l slice:num(f[@"slice"])
                        withBytes:data.bytes bytesPerRow:bpr bytesPerImage:bpi];
            // read the level straight back and compare, so an upload/layout fault is told apart from a sampling fault
            NSUInteger tbpp = bytes_per_pixel(d.pixelFormat);
            if (data.length && d.textureType == MTLTextureType2D && d.sampleCount == 1 && bpr == tw * tbpp &&
                data.length >= tw * th * tbpp) {
               NSMutableData *rb = [NSMutableData dataWithLength:tw * th * tbpp];
               [tex getBytes:rb.mutableBytes bytesPerRow:bpr fromRegion:MTLRegionMake2D(0, 0, tw, th) mipmapLevel:l];
               const uint8_t *a = data.bytes, *b = rb.bytes;
               NSUInteger bad = 0, first = (NSUInteger)-1;
               for (NSUInteger i = 0; i < tw * th * tbpp; i++)
                  if (a[i] != b[i]) {
                     if (first == (NSUInteger)-1)
                        first = i;
                     bad++;
                  }
               if (bad)
                  printf("relish-replay: texture %s level %lu %lux%lu readback differs in %lu of %lu bytes, first at row %lu "
                         "column %lu\n", k.UTF8String, (unsigned long)l, (unsigned long)tw, (unsigned long)th,
                         (unsigned long)bad, (unsigned long)(tw * th * tbpp), (unsigned long)(first / bpr),
                         (unsigned long)(first % bpr / tbpp));
               else if (tw * th > 1)
                  printf("relish-replay: texture %s level %lu %lux%lu readback matches\n", k.UTF8String, (unsigned long)l,
                         (unsigned long)tw, (unsigned long)th);
            }
         }
         texCache[k] = tex;
         if (d.textureType == MTLTextureType2D && d.sampleCount == 1 && !widen && !half && [x[@"files"] count])
            texFiles[k] = [x[@"files"] firstObject];
         if (num(x[@"stage"]) == 1)
            [enc setVertexTexture:tex atIndex:num(x[@"index"])];
         else
            [enc setFragmentTexture:tex atIndex:num(x[@"index"])];
         nt++;
      }
      for (NSDictionary *x in cap[@"samplers"]) {
         NSDictionary *sd = x[@"descriptor"];
         MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
         if ([sd isKindOfClass:[NSDictionary class]]) {
            d.minFilter = (MTLSamplerMinMagFilter)num(sd[@"min_filter"]);
            d.magFilter = (MTLSamplerMinMagFilter)num(sd[@"mag_filter"]);
            d.mipFilter = (MTLSamplerMipFilter)num(sd[@"mip_filter"]);
            d.sAddressMode = (MTLSamplerAddressMode)num(sd[@"s_address"]);
            d.tAddressMode = (MTLSamplerAddressMode)num(sd[@"t_address"]);
            d.rAddressMode = (MTLSamplerAddressMode)num(sd[@"r_address"]);
            d.borderColor = (MTLSamplerBorderColor)num(sd[@"border_color"]);
            d.normalizedCoordinates = num(sd[@"normalized"]) != 0;
            d.maxAnisotropy = MAX(1, num(sd[@"max_anisotropy"]));
            d.compareFunction = (MTLCompareFunction)num(sd[@"compare"]);
            d.lodAverage = num(sd[@"lod_average"]) != 0;
            d.lodMinClamp = (float)dnum(sd[@"lod_min"]);
            d.lodMaxClamp = (float)dnum(sd[@"lod_max"]);
            if (nearest) {
               d.minFilter = d.magFilter = MTLSamplerMinMagFilterNearest;
               d.mipFilter = MTLSamplerMipFilterNotMipmapped;
            }
         } else {
            printf("relish-replay: sampler %s has no descriptor (default sampler)\n",
                   key(x[@"stage"], x[@"index"]).UTF8String);
         }
         id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:d];
         if (num(x[@"stage"]) == 1)
            [enc setVertexSamplerState:smp atIndex:num(x[@"index"])];
         else
            [enc setFragmentSamplerState:smp atIndex:num(x[@"index"])];
      }

      NSDictionary *dr = cap[@"draw"];
      if ([dr[@"kind"] isEqual:@"indexed"]) {
         id<MTLBuffer> ib = bufferFor(dr[@"index_file"]);
         if (!ib) {
            printf("relish-replay: index buffer missing\n");
            return;
         }
         [enc drawIndexedPrimitives:(MTLPrimitiveType)num(dr[@"primitive"]) indexCount:num(dr[@"count"])
                          indexType:(MTLIndexType)num(dr[@"index_type"]) indexBuffer:ib
                  indexBufferOffset:num(dr[@"index_offset"]) instanceCount:MAX(1, num(dr[@"instances"]))
                         baseVertex:[dr[@"base_vertex"] integerValue] baseInstance:num(dr[@"base_instance"])];
      } else {
         [enc drawPrimitives:(MTLPrimitiveType)num(dr[@"primitive"]) vertexStart:num(dr[@"start"])
                 vertexCount:num(dr[@"count"]) instanceCount:MAX(1, num(dr[@"instances"]))
                baseInstance:num(dr[@"base_instance"])];
      }
      };
      encodeDraw(enc);
      [enc endEncoding];

      NSUInteger bpp = bytes_per_pixel(fmt);
      id<MTLBuffer> back = [dev newBufferWithLength:w * h * bpp options:MTLResourceStorageModeShared];
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      [blit copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(w, h, 1) toBuffer:back destinationOffset:0
     destinationBytesPerRow:w * bpp destinationBytesPerImage:w * h * bpp];
      [blit endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status == MTLCommandBufferStatusError)
         printf("relish-replay: command buffer error: %s\n", cb.error.localizedDescription.UTF8String ?: "?");

      /* the picture and how much of it the draw changed */
      const uint8_t *px = back.contents;
      [[NSData dataWithBytes:px length:w * h * bpp] writeToFile:[out stringByAppendingString:@".raw"] atomically:NO];
      NSMutableData *ppm = [NSMutableData data];
      [ppm appendData:[[NSString stringWithFormat:@"P6\n%lu %lu\n255\n", (unsigned long)w, (unsigned long)h]
                         dataUsingEncoding:NSASCIIStringEncoding]];
      NSUInteger changed = 0, black = 0, transparent = 0;
      double sum[4] = {0, 0, 0, 0};
      for (NSUInteger i = 0; i < w * h; i++) {
         float c[4];
         pixel(fmt, px + i * bpp, c);
         uint8_t rgb[3];
         for (int k = 0; k < 3; k++) {
            float x = isnan(c[k]) ? 0 : fminf(fmaxf(c[k], 0), 1);
            rgb[k] = (uint8_t)lrintf(x * 255);
         }
         [ppm appendBytes:rgb length:3];
         for (int k = 0; k < 4; k++)
            sum[k] += isnan(c[k]) ? 0 : c[k];
         if (fabsf(c[0] - (float)clear[0]) > 0.02f || fabsf(c[1] - (float)clear[1]) > 0.02f ||
             fabsf(c[2] - (float)clear[2]) > 0.02f || fabsf(c[3] - (float)clear[3]) > 0.02f)
            changed++;
         if (c[0] < 0.03f && c[1] < 0.03f && c[2] < 0.03f)
            black++;
         if (c[3] < 0.03f)
            transparent++;
      }
      [ppm writeToFile:[out stringByAppendingString:@".ppm"] atomically:NO];
      double n = (double)(w * h);
      printf("relish-replay: %lux%lu format %lu, %lu textures bound: changed %.1f%%, black %.1f%%, alpha 0 %.1f%%, "
             "mean %.3f %.3f %.3f %.3f -> %s.ppm\n",
             (unsigned long)w, (unsigned long)h, (unsigned long)fmt, (unsigned long)nt, 100 * changed / n,
             100 * black / n, 100 * transparent / n, sum[0] / n, sum[1] / n, sum[2] / n, sum[3] / n, out.UTF8String);

      /* --compare: this draw's picture against another run's OUT.raw (the other driver's), as 0..255 per channel */
      if (compare) {
         NSData *other = [NSData dataWithContentsOfFile:compare];
         if (other.length != w * h * bpp) {
            printf("relish-replay: compare: %s is %lu bytes, not %lu\n", compare.UTF8String, (unsigned long)other.length,
                   (unsigned long)(w * h * bpp));
         } else {
            const uint8_t *q = other.bytes;
            NSUInteger diff = 0, big = 0;
            float worst = 0;
            for (NSUInteger i = 0; i < w * h; i++) {
               float a[4], b[4], d = 0;
               pixel(fmt, px + i * bpp, a);
               pixel(fmt, q + i * bpp, b);
               for (int k = 0; k < 4; k++) {
                  float x = fabsf((isnan(a[k]) ? 0 : a[k]) - (isnan(b[k]) ? 0 : b[k]));
                  d = fmaxf(d, x);
               }
               if (d > 1.5f / 255)
                  diff++;
               if (d > 0.1f)
                  big++;
               worst = fmaxf(worst, d);
            }
            printf("relish-replay: compare: %s: %lu of %lu pixels differ (%lu by more than 10%%, worst %.0f/255)\n",
                   diff ? "DIFFER" : "MATCH", (unsigned long)diff, (unsigned long)(w * h), (unsigned long)big,
                   worst * 255);
         }
      }

      /* --repeat: the same draw again in this process (shader already compiled), each compared with the first */
      for (int r = 1; r < repeat; r++) {
         id<MTLCommandBuffer> cb2 = [q commandBuffer];
         id<MTLRenderCommandEncoder> enc2 = [cb2 renderCommandEncoderWithDescriptor:pass];
         encodeDraw(enc2);
         [enc2 endEncoding];
         id<MTLBuffer> back2 = [dev newBufferWithLength:w * h * bpp options:MTLResourceStorageModeShared];
         id<MTLBlitCommandEncoder> b2 = [cb2 blitCommandEncoder];
         [b2 copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(w, h, 1) toBuffer:back2 destinationOffset:0
      destinationBytesPerRow:w * bpp destinationBytesPerImage:w * h * bpp];
         [b2 endEncoding];
         [cb2 commit];
         [cb2 waitUntilCompleted];
         const uint8_t *p2 = back2.contents;
         NSUInteger diff = 0;
         double s2[4] = {0, 0, 0, 0};
         for (NSUInteger i = 0; i < w * h; i++) {
            if (memcmp(px + i * bpp, p2 + i * bpp, bpp))
               diff++;
            float c[4];
            pixel(fmt, p2 + i * bpp, c);
            for (int k = 0; k < 4; k++)
               s2[k] += isnan(c[k]) ? 0 : c[k];
         }
         printf("relish-replay: repeat %d: %lu of %lu pixels differ from the first draw, mean %.3f %.3f %.3f %.3f\n", r,
                (unsigned long)diff, (unsigned long)(w * h), s2[0] / n, s2[1] / n, s2[2] / n, s2[3] / n);
      }

      /* --gpu-check: copy every buffer and 2D texture with the GPU into a fresh buffer and compare with the captured
       * bytes, which shows whether the GPU sees what the CPU wrote (the readback check only shows the CPU) */
      if (gpuCheck) {
         for (NSString *file in bufs) {
            id<MTLBuffer> src = bufs[file];
            NSData *want = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:file]];
            NSUInteger len = MIN(src.length, want.length);
            id<MTLBuffer> dst = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> c3 = [q commandBuffer];
            id<MTLBlitCommandEncoder> be = [c3 blitCommandEncoder];
            [be copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:len];
            [be endEncoding];
            [c3 commit];
            [c3 waitUntilCompleted];
            const uint8_t *a = want.bytes, *b = dst.contents;
            NSUInteger bad = 0, first = 0;
            for (NSUInteger i = 0; i < len; i++)
               if (a[i] != b[i] && !bad++)
                  first = i;
            if (bad)
               printf("relish-replay: gpu check %s: %lu of %lu bytes differ, first at byte %lu (want %02x got %02x)\n",
                      file.UTF8String, (unsigned long)bad, (unsigned long)len, (unsigned long)first, a[first], b[first]);
            else
               printf("relish-replay: gpu check %s: all %lu bytes match\n", file.UTF8String, (unsigned long)len);
         }
         for (NSString *k in texFiles) {
            id<MTLTexture> t = texCache[k];
            NSDictionary *f = texFiles[k];
            NSData *want = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:f[@"file"]]];
            NSUInteger tbpp = bytes_per_pixel(t.pixelFormat), row = t.width * tbpp;
            if (num(f[@"bytes_per_row"]) != row || want.length < row * t.height || t.width * t.height <= 1)
               continue;
            id<MTLBuffer> dst = [dev newBufferWithLength:row * t.height options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> c3 = [q commandBuffer];
            id<MTLBlitCommandEncoder> be = [c3 blitCommandEncoder];
            [be copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                     sourceSize:MTLSizeMake(t.width, t.height, 1) toBuffer:dst destinationOffset:0
         destinationBytesPerRow:row destinationBytesPerImage:row * t.height];
            [be endEncoding];
            [c3 commit];
            [c3 waitUntilCompleted];
            const uint8_t *a = want.bytes, *b = dst.contents;
            NSUInteger bad = 0, first = 0;
            for (NSUInteger i = 0; i < row * t.height; i++)
               if (a[i] != b[i] && !bad++)
                  first = i;
            if (bad)
               printf("relish-replay: gpu check texture %s %lux%lu: %lu of %lu bytes differ, first at row %lu column %lu\n",
                      k.UTF8String, (unsigned long)t.width, (unsigned long)t.height, (unsigned long)bad,
                      (unsigned long)(row * t.height), (unsigned long)(first / row), (unsigned long)(first % row / tbpp));
            else
               printf("relish-replay: gpu check texture %s %lux%lu: all bytes match\n", k.UTF8String,
                      (unsigned long)t.width, (unsigned long)t.height);
         }
      }
   }
   return 0;
}
