// pixels JOB ...: pixels.py's jobs on this Mac's GPU, a 2x2 target a set; results in JOB.metal. SPDX-License-Identifier: MIT
#import <Metal/Metal.h>
#define HEX(c) ((c) <= '9' ? (c) - '0' : (c) - 'a' + 10)
static MTLPixelFormat format(int comps) { return comps == 1 ? MTLPixelFormatR32Float : comps == 2 || comps == 3 ? MTLPixelFormatRG32Float : MTLPixelFormatRGBA32Float; }
static id<MTLDevice> d; static id<MTLCommandQueue> q;
static NSString *run(NSString *path, NSMutableString *out) {
	NSArray<NSString *> *lines = [[NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil] componentsSeparatedByString:@"\n"]; NSError *e;
	MTLRenderPipelineDescriptor *p = [MTLRenderPipelineDescriptor new]; MTLFunctionConstantValues *k = [MTLFunctionConstantValues new]; id<MTLLibrary> vl = nil, fl = nil; NSString *fn = nil; id<MTLRenderPipelineState> ps = nil;
	NSMutableDictionary<NSNumber *, id<MTLBuffer>> *bufs = [NSMutableDictionary new]; NSMutableDictionary<NSNumber *, id<MTLTexture>> *texs = [NSMutableDictionary new]; NSMutableArray<NSNumber *> *vary = [NSMutableArray new];
	NSMutableIndexSet *smp = [NSMutableIndexSet new]; NSMutableDictionary<NSNumber *, NSNumber *> *outs = [NSMutableDictionary new]; int set = -1;
	NSString *kn = nil; id<MTLComputePipelineState> cs = nil;
	for (NSUInteger li = 1; li <= lines.count; li++) {
		NSArray<NSString *> *w = li < lines.count ? [lines[li] componentsSeparatedByString:@" "] : @[@"set"]; NSString *c = w[0];
		if ([c isEqual:@"vlib"]) { if (!(vl = [d newLibraryWithURL:[NSURL fileURLWithPath:w[1]] error:&e])) return [@"vertex library " stringByAppendingString:e.localizedDescription]; }
		else if ([c isEqual:@"flib"]) { fn = w[2]; if (!(fl = [d newLibraryWithURL:[NSURL fileURLWithPath:w[1]] error:&e])) return [@"library " stringByAppendingString:e.localizedDescription]; }
		else if ([c isEqual:@"const"]) { uint8_t b[64] = {0}; NSString *h = w[3]; for (NSUInteger i = 0; i < h.length / 2 && i < 64; i++) b[i] = strtoul([h substringWithRange:NSMakeRange(2 * i, 2)].UTF8String, NULL, 16); [k setConstantValue:b type:w[2].integerValue atIndex:w[1].integerValue]; }
		else if ([c isEqual:@"out"]) outs[@(w[1].intValue)] = @(w[2].intValue);
		else if ([c isEqual:@"smp"]) [smp addIndex:w[1].integerValue];
		else if ([c isEqual:@"vary"]) for (int i = 0; i < 12; i++) [vary addObject:@(w[3 + i].doubleValue)];
		else if ([c isEqual:@"buf"]) { NSString *h = w[2]; const char *s = h.UTF8String; NSUInteger n = h.length / 2; id<MTLBuffer> b = [d newBufferWithLength:MAX(n, 16) options:0]; for (NSUInteger i = 0; i < n; i++) ((uint8_t *)b.contents)[i] = HEX(s[2 * i]) << 4 | HEX(s[2 * i + 1]); bufs[@(w[1].intValue)] = b; }
		else if ([c isEqual:@"tex"]) {
			MTLTextureDescriptor *t = [MTLTextureDescriptor new]; t.textureType = w[2].integerValue; t.pixelFormat = MTLPixelFormatRGBA32Float; int W = w[3].intValue, H = w[4].intValue, L = w[5].intValue; t.width = W; t.height = H; if (t.textureType == MTLTextureType3D) t.depth = L; else t.arrayLength = L; t.usage = MTLTextureUsageShaderRead;
			id<MTLTexture> x = [d newTextureWithDescriptor:t]; float f[16]; for (int i = 0; i < 16; i++) f[i] = w[6 + i].floatValue; float *px = malloc(W * H * 16);
			for (int l = 0; l < L; l++) { for (int y = 0; y < H; y++) for (int xx = 0; xx < W; xx++) for (int ch = 0; ch < 4; ch++) px[(y * W + xx) * 4 + ch] = f[ch] + xx * f[4 + ch] + y * f[8 + ch] + l * f[12 + ch];
				BOOL three = t.textureType == MTLTextureType3D; [x replaceRegion:three ? MTLRegionMake3D(0, 0, l, W, H, 1) : MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 slice:three ? 0 : l withBytes:px bytesPerRow:W * 16 bytesPerImage:W * H * 16]; }
			free(px); texs[@(w[1].intValue)] = x; }
		else if ([c isEqual:@"klib"]) { kn = w[2]; if (!(fl = [d newLibraryWithURL:[NSURL fileURLWithPath:w[1]] error:&e])) return [@"library " stringByAppendingString:e.localizedDescription]; }
		else if ([c isEqual:@"set"] && kn) { /* a vertex function's kernel: 4 threads, 32 vectors of output each */
			if (!cs) { id<MTLFunction> f = [fl newFunctionWithName:kn constantValues:k error:&e]; if (!f) return [@"function " stringByAppendingString:e.localizedDescription]; if (!(cs = [d newComputePipelineStateWithFunction:f error:&e])) return [@"pipeline " stringByAppendingString:e.localizedDescription]; }
			if (set >= 0) {
				id<MTLBuffer> o = [d newBufferWithLength:4 * 32 * 16 options:0]; id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder]; [en setComputePipelineState:cs];
				for (NSNumber *b in bufs) [en setBuffer:bufs[b] offset:0 atIndex:b.intValue]; [en setBuffer:o offset:0 atIndex:30]; [en dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)]; [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
				if (cb.error) return [@"run " stringByAppendingString:cb.error.localizedDescription]; for (int i = 0; i < 2048; i++) [out appendFormat:@"%02x", ((uint8_t *)o.contents)[i]]; [out appendString:@"\n"];
			}
			set++;
		}
		else if ([c isEqual:@"set"]) {
			if (!ps) {
				p.vertexFunction = [vl newFunctionWithName:@"relish_vertex"]; id<MTLFunction> f = [fl newFunctionWithName:fn constantValues:k error:&e]; if (!f) return [@"function " stringByAppendingString:e.localizedDescription]; p.fragmentFunction = f;
				for (NSNumber *o in outs) p.colorAttachments[o.intValue].pixelFormat = format(outs[o].intValue);
				if (!(ps = [d newRenderPipelineStateWithDescriptor:p error:&e])) return [@"pipeline " stringByAppendingString:e.localizedDescription];
			}
			if (set >= 0) {
				MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new]; NSMutableDictionary<NSNumber *, id<MTLTexture>> *t = [NSMutableDictionary new];
				for (NSNumber *o in outs) { MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format(outs[o].intValue) width:2 height:2 mipmapped:NO]; td.usage = MTLTextureUsageRenderTarget; t[o] = [d newTextureWithDescriptor:td]; MTLRenderPassColorAttachmentDescriptor *a = rp.colorAttachments[o.intValue]; a.texture = t[o]; a.loadAction = MTLLoadActionClear; a.clearColor = MTLClearColorMake(0.25, 0.5, 0.75, 0.625); a.storeAction = MTLStoreActionStore; }
				id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLRenderCommandEncoder> en = [cb renderCommandEncoderWithDescriptor:rp]; if (!en) return @"no encoder"; [en setRenderPipelineState:ps]; [en setFrontFacingWinding:MTLWindingCounterClockwise];
				float v[40 * 12]; for (NSUInteger i = 0; i < vary.count; i++) v[i] = vary[i].floatValue; [en setVertexBytes:v length:MAX(vary.count * 4, 16) atIndex:0];
				for (NSNumber *b in bufs) [en setFragmentBuffer:bufs[b] offset:0 atIndex:b.intValue]; for (NSNumber *x in texs) [en setFragmentTexture:texs[x] atIndex:x.intValue];
				MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new]; sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear; id<MTLSamplerState> ss = [d newSamplerStateWithDescriptor:sd]; [smp enumerateIndexesUsingBlock:^(NSUInteger i, BOOL *stop) { [en setFragmentSamplerState:ss atIndex:i]; }];
				[en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; [en endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (cb.error) return [@"run " stringByAppendingString:cb.error.localizedDescription];
				for (NSNumber *o in outs) { uint32_t px[16] = {0}, raw[16]; const int n = outs[o].intValue == 1 ? 1 : outs[o].intValue == 2 || outs[o].intValue == 3 ? 2 : 4; [t[o] getBytes:raw bytesPerRow:8 * n fromRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0]; for (int i = 0; i < 4; i++) memcpy(px + 4 * i, raw + n * i, 4 * n); for (int i = 0; i < 4; i++) [out appendFormat:@"%d %d %d %08x %08x %08x %08x\n", set, i, o.intValue, px[4 * i], px[4 * i + 1], px[4 * i + 2], px[4 * i + 3]]; }
			}
			set++; [vary removeAllObjects];
		}
	}
	return nil;
}
int main(int argc, char **argv) { @autoreleasepool { d = MTLCreateSystemDefaultDevice(); q = [d newCommandQueue]; if (!d.supports32BitFloatFiltering) fprintf(stderr, "no filtering of 32-bit floats here\n");
	dispatch_apply(argc - 1, dispatch_get_global_queue(0, 0), ^(size_t i) { @autoreleasepool { NSString *p = @(argv[i + 1]); NSMutableString *o = [NSMutableString new]; NSString *w = run(p, o); if (w) [o appendFormat:@"refused %@\n", [w stringByReplacingOccurrencesOfString:@"\n" withString:@" "]]; [o writeToFile:[p stringByAppendingString:@".metal"] atomically:NO encoding:NSUTF8StringEncoding error:nil]; } }); } }
