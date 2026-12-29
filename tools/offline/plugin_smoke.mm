/* relish-plugin-smoke DIR: UniXNU's Metal frontend as the plugin has it since 405 (RELISH_NATIVE, tools/m5/relish_plugin.c, direct nmb_* calls),
 * in this process, on the device that executes nothing (fake_iokit.c): a device, a library, pipelines with reflection, a pass with draws, a blit, a
 * dispatch, refusals. DIR has tests/run.sh's metallibs. Copyright 2026 Project Relish. SPDX-License-Identifier: MIT */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "NativeBridgeMetalFrontend.h"
extern "C" bool relish_plugin_start(void);
extern "C" void *relish_nmb_symbol(const char *name);
#include <string>
#include "relish_flags.h"
#if RELISH_ARGBUF
/* where an encoder puts things: a constant by its pointer, a buffer by its address looked for in the bytes */
static std::string layout(id<MTLDevice> d, id<MTLArgumentEncoder> e, NSUInteger nconst, const NSUInteger *consts, NSUInteger buffer) {
	if (!e) return "none";
	id<MTLBuffer> b = [d newBufferWithLength:4096 options:MTLResourceStorageModeShared], x = [d newBufferWithLength:64 options:MTLResourceStorageModeShared];
	memset(b.contents, 0, 4096);
	[e setArgumentBuffer:b offset:256];
	std::string s = "length " + std::to_string(e.encodedLength) + " alignment " + std::to_string(e.alignment);
	for (NSUInteger i = 0; i < nconst; i++) {
		void *p = [e constantDataAtIndex:consts[i]];
		s += " c" + std::to_string(consts[i]) + "@" + (p ? std::to_string((uint8_t *)p - (uint8_t *)b.contents - 256) : std::string("nil"));
	}
	[e setBuffer:x offset:16 atIndex:buffer];
	const uint64_t want = x.gpuAddress + 16;
	for (NSUInteger i = 0; i + 8 <= 2048; i += 8)
		if (!memcmp((uint8_t *)b.contents + i, &want, 8)) s += " buffer@" + std::to_string((long)i - 256);
	return s;
}
static MTLArgumentDescriptor *argument(NSUInteger index, MTLDataType type, NSUInteger n) {
	MTLArgumentDescriptor *a = [MTLArgumentDescriptor argumentDescriptor];
	a.index = index; a.dataType = type; a.arrayLength = n;
	if (type == MTLDataTypeTexture) a.textureType = MTLTextureType2D;
	return a;
}
#endif
#define NEED(x, ...) do { if (!(x)) { printf("FAIL " __VA_ARGS__); printf("\n"); return 1; } printf("ok   " __VA_ARGS__); printf("\n"); } while (0)
/* relish-plugin-smoke DIR fuzz [FRAMES] [SEED]: random bindings, by every setter there is, several encoders and command buffers in a row; before each
 * draw reaches the hardware's command stream, what the shaders will really read is compared with what was last set (rg_bound). */
#include <deque>
#include <map>
#include <random>
extern "C" {
struct rg_device;
extern void (*rg_draw_hook)(rg_device *);
uint64_t rg_bound(rg_device *, unsigned, unsigned, const void **);
const void *rg_bound_texture(rg_device *, unsigned, unsigned);
}
struct Slot { int buffer = -1; uint64_t offset = 0; std::vector<uint8_t> bytes; };
struct Want { Slot v[2], f; int tex[2]; int shader; };
static std::deque<Want> gWant;
static std::map<int, uint64_t> gBase;            /* a buffer's address, as the first draw with it had it */
static std::map<int, const void *> gTexture;
static uint64_t gChecked, gWrong;
static void check(rg_device *dev) {
	if (gWant.empty()) { gWrong++; printf("a draw nobody asked for\n"); return; }
	const Want w = gWant.front(); gWant.pop_front(); gChecked++;
	const void *cpu = nullptr;
	auto slot = [&](const char *what, unsigned stage, unsigned metal, const Slot &s) {
		const void *p = nullptr, *c = nullptr; rg_bound(dev, stage, 0, &p); uint32_t rest; memcpy(&rest, (const char *)p + stage * 128 + 4 * metal, 4);
		const uint64_t at = rg_bound(dev, stage, 1 + metal, &c) + (s.buffer >= 0 ? rest : 0); bool ok;
		if (s.buffer >= 0) { auto b = gBase.find(s.buffer); if (b == gBase.end()) b = gBase.emplace(s.buffer, at - s.offset).first; ok = at == b->second + s.offset; }
		else ok = c && !rest && !memcmp(c, s.bytes.data(), s.bytes.size());
		if (!ok && gWrong++ < 12) printf("draw %llu shader %d %s buffer %u: wanted %s %d + %llu, got %#llx (rest %u)\n", gChecked, w.shader, what, metal, s.buffer >= 0 ? "buffer" : "bytes", s.buffer, s.offset, at, rest);
	};
	(void)cpu; slot("vertex", 0, 0, w.v[0]); slot("vertex", 0, 1, w.v[1]); slot("fragment", 1, 0, w.f);
	for (int t = 0; t < w.shader; t++) { const void *r = rg_bound_texture(dev, 1, t); auto x = gTexture.emplace(w.tex[t], r).first; if (x->second != r && gWrong++ < 12) printf("draw %llu texture %d: wanted %d\n", gChecked, t, w.tex[t]); }
}
static int fuzz(id<MTLDevice> d, id<MTLLibrary> lib, int frames, unsigned seed) {
	NSError *e = nil; std::mt19937 rng(seed); auto R = [&](unsigned n) { return (unsigned)(rng() % n); };
	id<MTLRenderPipelineState> ps[3]; NSString *fs[3] = {@"f_solid", @"f_image", @"f_image2"}; MTLRenderPipelineDescriptor *rp = [MTLRenderPipelineDescriptor new]; rp.vertexFunction = [lib newFunctionWithName:@"v_quad"]; rp.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
	for (int i = 0; i < 3; i++) { rp.fragmentFunction = [lib newFunctionWithName:fs[i]]; ps[i] = [d newRenderPipelineStateWithDescriptor:rp error:&e]; if (!ps[i]) return 1; }
	MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:64 mipmapped:NO]; td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	NSMutableArray<id<MTLTexture>> *t = [NSMutableArray array]; for (int i = 0; i < 12; i++) [t addObject:[d newTextureWithDescriptor:td]];
	NSMutableArray<id<MTLBuffer>> *b = [NSMutableArray array]; for (int i = 0; i < 9; i++) [b addObject:[d newBufferWithLength:i == 8 ? 4096 : 65536 options:MTLResourceStorageModeShared]];
	id<MTLSamplerState> smp = [d newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]]; id<MTLCommandQueue> q = [d newCommandQueue]; rg_draw_hook = check;
	for (int n = 0; n < frames; n++) @autoreleasepool {
		id<MTLCommandBuffer> cb = [q commandBuffer];
		for (unsigned pass = 0, passes = 1 + R(4); pass < passes; pass++) {
			MTLRenderPassDescriptor *pd = [MTLRenderPassDescriptor renderPassDescriptor]; pd.colorAttachments[0].texture = t[R(4)]; pd.colorAttachments[0].loadAction = MTLLoadActionLoad; pd.colorAttachments[0].storeAction = MTLStoreActionStore;
			id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:pd]; [r setFragmentSamplerState:smp atIndex:0]; Want w = {}; w.shader = -1;
			auto set = [&](bool frag, int index, Slot &s, bool first) {
				const unsigned how = R(8); const uint64_t off = 4 * R(R(3) ? 64 * 16 : 16000) & (R(3) ? ~15ull : ~3ull);
				if (how < 2) { std::vector<uint8_t> x(64 + 16 * R(5)); for (auto &y : x) y = rng(); if (frag) [r setFragmentBytes:x.data() length:x.size() atIndex:index]; else [r setVertexBytes:x.data() length:x.size() atIndex:index]; s = {-1, 0, x}; }
				else if (how < 4 && !first && s.buffer >= 0) { if (frag) [r setFragmentBufferOffset:off atIndex:index]; else [r setVertexBufferOffset:off atIndex:index]; s.offset = off; }
				else { const int k = R(8); if (frag) [r setFragmentBuffer:b[k] offset:off atIndex:index]; else [r setVertexBuffer:b[k] offset:off atIndex:index]; s = {k, off, {}}; } };
			auto tex = [&](int i) { w.tex[i] = 4 + R(8); [r setFragmentTexture:t[w.tex[i]] atIndex:i]; };
			set(false, 0, w.v[0], true); set(false, 1, w.v[1], true); set(true, 0, w.f, true); tex(0); tex(1);
			for (unsigned i = 0, draws = 1 + R(24); i < draws; i++) {
				if (w.shader < 0 || !R(3)) { w.shader = R(3); [r setRenderPipelineState:ps[w.shader]]; }
				if (!R(2)) set(false, 0, w.v[0], false); if (!R(3)) set(false, 1, w.v[1], false); if (!R(2)) set(true, 0, w.f, false); if (!R(3)) tex(R(2));
				gWant.push_back(w);
				if (R(2)) [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; else [r drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 indexType:MTLIndexTypeUInt16 indexBuffer:b[8] indexBufferOffset:0];
			}
			[r endEncoding];
		}
		[cb commit]; if (!R(4)) [cb waitUntilCompleted]; if (cb.error) { printf("FAIL %s\n", cb.error.localizedDescription.UTF8String); return 1; }
	}
	id<MTLCommandBuffer> last = [q commandBuffer]; [last commit]; [last waitUntilCompleted]; rg_draw_hook = nullptr;
	printf("fuzz seed %u: %llu draws checked, %zu never drawn, %llu wrong\n%s\n", seed, gChecked, gWant.size(), gWrong, gWrong || gWant.size() ? "FAIL" : "PASS"); return gWrong || gWant.size();
}
/* relish-plugin-smoke DIR bench [SECONDS]: what drawing costs the CPU, everything but the GPU: command buffers as Core Animation makes them (short passes,
 * another texture for nearly every draw, a pass's target read by a later one). Prints ns a draw; `sample` it for where they go. */
#include <mach/mach_time.h>
#include <time.h>
static int bench(id<MTLDevice> d, id<MTLLibrary> lib, double seconds) {
	NSError *e = nil;
	MTLRenderPipelineDescriptor *rp = [MTLRenderPipelineDescriptor new];
	rp.vertexFunction = [lib newFunctionWithName:@"v_quad"];
	rp.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
	rp.colorAttachments[0].blendingEnabled = YES;
	rp.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
	id<MTLRenderPipelineState> ps[3];
	NSString *fs[3] = {@"f_solid", @"f_image", @"f_image2"};
	for (int i = 0; i < 3; i++) {
		rp.fragmentFunction = [lib newFunctionWithName:fs[i]];
		ps[i] = [d newRenderPipelineStateWithDescriptor:rp error:&e];
		if (!ps[i]) { printf("FAIL %s\n", e.description.UTF8String); return 1; }
	}
	MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:256 height:256 mipmapped:NO];
	td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	NSMutableArray<id<MTLTexture>> *t = [NSMutableArray array];
	for (int i = 0; i < 64; i++) { id<MTLTexture> x = [d newTextureWithDescriptor:td]; if (!x) { printf("bench: no memory for texture %d: nil\n", i); return 0; } [t addObject:x]; }
	id<MTLBuffer> ring = [d newBufferWithLength:1 << 20 options:MTLResourceStorageModeShared], ib = [d newBufferWithLength:4096 options:MTLResourceStorageModeShared];
	id<MTLSamplerState> smp = [d newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
	id<MTLCommandQueue> q = [d newCommandQueue];
	const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW), c0 = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID);
	uint64_t draws = 0, frames = 0, now = t0, own = 0;
	NSUInteger at = 0;
	for (; now - t0 < seconds * 1e9; now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) @autoreleasepool {
		const uint64_t f0 = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
		id<MTLCommandBuffer> cb = [q commandBuffer];
		static const int shape[] = {1, 2, 9, 1, 4, 16, 2, 40, 1, 7};
		for (size_t p = 0; p < sizeof shape / sizeof *shape; p++) {
			MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
			pass.colorAttachments[0].texture = t[p % 8];
			pass.colorAttachments[0].loadAction = p % 3 ? MTLLoadActionLoad : MTLLoadActionClear;
			pass.colorAttachments[0].storeAction = MTLStoreActionStore;
			id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:pass];
			for (int i = 0; i < shape[p]; i++, draws++) {
				const int k = (int)((draws * 7 + i) % 5);
				[r setRenderPipelineState:ps[k == 0 ? 0 : k < 4 ? 1 : 2]];
				at = (at + 256) % (1 << 20);
				[r setVertexBuffer:ring offset:at atIndex:0];
				[r setVertexBuffer:ring offset:(at + (frames ? 64 : 68)) atIndex:1]; /* (the first frame: no multiple of 16, 418) */
				[r setFragmentBuffer:ring offset:(at + 128) atIndex:0];
				if (k) { [r setFragmentTexture:t[8 + (draws * 13) % 56] atIndex:0]; [r setFragmentSamplerState:smp atIndex:0]; }
				if (k == 4) [r setFragmentTexture:t[(p + 7) % 8] atIndex:1];
				[r setScissorRect:(MTLScissorRect){(NSUInteger)i, 0, 128, 128}];
				[r drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16 indexBuffer:ib indexBufferOffset:0];
			}
			[r endEncoding];
		}
		[cb commit];
		own += clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - f0;
		if (++frames % 3 == 0) { [cb waitUntilCompleted]; if (cb.error) { printf("bench: frame %llu refused: %s\n", frames, cb.error.localizedDescription.UTF8String); return 0; } }
	}
	const uint64_t c1 = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID);
	printf("bench: %llu frames of 10 passes and 83 draws; CPU a draw: %.0f ns in all, %.0f ns on the drawing thread; %.1f us a frame\n", frames, (double)(c1 - c0) / draws,
	       (double)own / draws, (double)(c1 - c0) / frames / 1000);
	return 0;
}
int main(int argc, char **argv) {
	@autoreleasepool {
		setvbuf(stdout, nullptr, _IOLBF, 0);
		setenv("FD_DARWIN_SERVICE", "NativeAdrenoGpuPublished", 1);
		setenv("RELISH_NO_SHADER_CACHE", "1", 1);
		NEED(argc > 1 && relish_plugin_start(), "start");
		NEED(relish_nmb_symbol("nmb_gl_state") && relish_nmb_symbol("nmb_gl_resolve") && !relish_nmb_symbol("nmb_x"), "OpenGL's entry points");
		id<MTLDevice> d = native_bridge_metal_open(nullptr, NSTemporaryDirectory().fileSystemRepresentation, 1, nullptr);
		NEED(d, "device %s", d.name.UTF8String);
		NSError *e = nil;
		NSString *dir = @(argv[1]);
		NSData *file = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"tests.metallib"]];
		NEED(file, "tests.metallib");
		dispatch_data_t data = dispatch_data_create(file.bytes, file.length, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
		id<MTLLibrary> lib = [d newLibraryWithData:data error:&e];
		NEED(lib.functionNames.count, "library, %lu functions", (unsigned long)lib.functionNames.count);
		if (argc > 2 && !strcmp(argv[2], "fuzz")) {
			NSData *bf = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"bench.metallib"]];
			return fuzz(d, [d newLibraryWithData:dispatch_data_create(bf.bytes, bf.length, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT) error:&e], argc > 3 ? atoi(argv[3]) : 300, argc > 4 ? atoi(argv[4]) : 1);
		}
		if (argc > 2 && !strcmp(argv[2], "bench")) {
			NSData *bf = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"bench.metallib"]];
			return bench(d, [d newLibraryWithData:dispatch_data_create(bf.bytes, bf.length, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT) error:&e], argc > 3 ? atof(argv[3]) : 3);
		}
		MTLRenderPipelineDescriptor *rp = [MTLRenderPipelineDescriptor new];
		rp.vertexFunction = [lib newFunctionWithName:@"v_floats"];
		rp.fragmentFunction = [lib newFunctionWithName:@"f_plain"];
		NEED(rp.vertexFunction && rp.fragmentFunction, "functions");
		MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
		const MTLVertexFormat formats[] = {MTLVertexFormatFloat2, MTLVertexFormatUShort2, MTLVertexFormatUChar4};
		for (int i = 0; i < 3; i++) {
			vd.attributes[i].format = formats[i];
			vd.attributes[i].offset = i ? 4 + 4 * i : 0;
			vd.attributes[i].bufferIndex = 0;
		}
		vd.layouts[0].stride = 24;
		rp.vertexDescriptor = vd;
		rp.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
		MTLRenderPipelineReflection *refl = nil;
		id<MTLRenderPipelineState> rs = [d newRenderPipelineStateWithDescriptor:rp options:MTLPipelineOptionArgumentInfo reflection:&refl error:&e];
		NEED(rs, "render pipeline %s", e.localizedDescription.UTF8String ?: "");
		MTLRenderPipelineDescriptor *bad = [rp copy];
		bad.vertexFunction = [lib newFunctionWithName:@"v_far"];
		bad.fragmentFunction = [lib newFunctionWithName:@"f_effect"];
		id<MTLRenderPipelineState> none = [d newRenderPipelineStateWithDescriptor:bad error:&e];
		NEED(!none && e, "a pipeline without its linked function is nil: %s", e.localizedDescription.UTF8String);
		id<MTLComputePipelineState> cs = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k_fill"] error:&e];
		NEED(cs, "compute pipeline");
		MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
		td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
		id<MTLTexture> t = [d newTextureWithDescriptor:td];
		id<MTLBuffer> b = [d newBufferWithLength:65536 options:MTLResourceStorageModeShared];
		NEED(t && b, "texture and buffer");
		id<MTLBuffer> b2 = [d newBufferWithLength:65536 options:MTLResourceStorageModeShared];
		id<MTLCommandQueue> q = [d newCommandQueue];
		id<MTLCommandBuffer> cb = [q commandBuffer];
		MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
		pass.colorAttachments[0].texture = t;
		pass.colorAttachments[0].loadAction = MTLLoadActionClear;
		pass.colorAttachments[0].storeAction = MTLStoreActionStore;
		id<MTLRenderCommandEncoder> r = [cb renderCommandEncoderWithDescriptor:pass];
		[r setRenderPipelineState:rs];
		[r setVertexBuffer:b offset:0 atIndex:0];
		[r setVertexBuffer:b offset:256 atIndex:1];
		float bytes[16] = {};
		[r setFragmentBytes:bytes length:sizeof bytes atIndex:0];
		[r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[r drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16 indexBuffer:b indexBufferOffset:512];
		[r setVertexBuffer:b offset:260 atIndex:1]; /* (418: no multiple of 16) */
		[r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[r endEncoding];
#if RELISH_TESS
		{
			NSData *tf = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"tess.metallib"]];
			id<MTLLibrary> tl = [d newLibraryWithData:dispatch_data_create(tf.bytes, tf.length, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT) error:&e];
			id<MTLFunction> tri = [tl newFunctionWithName:@"v_tri"], quad = [tl newFunctionWithName:@"v_quad"], plain = [tl newFunctionWithName:@"v_plain"];
			NEED(tri.patchType == MTLPatchTypeTriangle && tri.patchControlPointCount == 3 && quad.patchType == MTLPatchTypeQuad && quad.patchControlPointCount == 4, "patch functions say what they are");
			NEED(plain.patchType == MTLPatchTypeQuad && plain.patchControlPointCount == -1 && rp.vertexFunction.patchType == MTLPatchTypeNone, "a patch without a count, and no patch");
			id<MTLRenderPipelineState> tp[3];
			for (int i = 0; i < 3; i++) {
				MTLRenderPipelineDescriptor *td = [MTLRenderPipelineDescriptor new];
				td.vertexFunction = i == 0 ? tri : i == 1 ? quad : plain;
				td.fragmentFunction = [tl newFunctionWithName:@"f_patch"];
				td.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
				td.tessellationFactorStepFunction = MTLTessellationFactorStepFunctionPerPatch;
				td.tessellationControlPointIndexType = i == 1 ? MTLTessellationControlPointIndexTypeUInt16 : MTLTessellationControlPointIndexTypeNone;
				if (i < 2) {
					MTLVertexDescriptor *v = [MTLVertexDescriptor new];
					const MTLVertexFormat f[5] = {MTLVertexFormatFloat4, MTLVertexFormatUInt4, MTLVertexFormatInt4, MTLVertexFormatFloat4, MTLVertexFormatHalf2};
					for (int k = 0; k < 5; k++) {
						v.attributes[k].format = f[k];
						v.attributes[k].bufferIndex = 5 + k;
						v.layouts[5 + k].stride = 24;
						v.layouts[5 + k].stepFunction = k < 3 ? MTLVertexStepFunctionPerPatchControlPoint : k == 3 ? MTLVertexStepFunctionPerPatch : MTLVertexStepFunctionPerInstance;
					}
					td.vertexDescriptor = v;
				}
				tp[i] = [d newRenderPipelineStateWithDescriptor:td error:&e];
				NEED(tp[i], "a pipeline of patches %d %s", i, e.localizedDescription.UTF8String ?: "");
			}
			id<MTLRenderCommandEncoder> t0 = [cb renderCommandEncoderWithDescriptor:pass];
			for (int k = 0; k < 10; k++) [t0 setVertexBuffer:b offset:k * 256 atIndex:k];
			[t0 setTessellationFactorBuffer:b offset:36 instanceStride:0];
			[t0 setTessellationFactorScale:2];
			[t0 setRenderPipelineState:tp[0]];
			[t0 drawPatches:3 patchStart:1 patchCount:4 patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:2 baseInstance:1];
			[t0 setRenderPipelineState:rs]; /* and vertices between patches */
			[t0 setFragmentBytes:bytes length:sizeof bytes atIndex:0];
			[t0 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
			[t0 setRenderPipelineState:tp[1]];
			[t0 drawIndexedPatches:4 patchStart:0 patchCount:2 patchIndexBuffer:b patchIndexBufferOffset:68 controlPointIndexBuffer:b controlPointIndexBufferOffset:130 instanceCount:1 baseInstance:0];
			[t0 drawIndexedPatches:4 patchIndexBuffer:nil patchIndexBufferOffset:0 controlPointIndexBuffer:b controlPointIndexBufferOffset:0 indirectBuffer:b indirectBufferOffset:512];
			[t0 setRenderPipelineState:tp[2]];
			[t0 drawPatches:4 patchIndexBuffer:nil patchIndexBufferOffset:0 indirectBuffer:b indirectBufferOffset:528];
			[t0 endEncoding];
			NEED(!cb.error, "draws of patches %s", cb.error.localizedDescription.UTF8String ?: "");
		}
#endif
#if RELISH_MORE
		{
			MTLRenderPassDescriptor *none = [MTLRenderPassDescriptor renderPassDescriptor];
			none.renderTargetWidth = 64; none.renderTargetHeight = 32; none.defaultRasterSampleCount = 1;
			id<MTLRenderCommandEncoder> n = [cb renderCommandEncoderWithDescriptor:none];
			NEED(n, "a render pass without attachments");
			[n setRenderPipelineState:rs];
			[n setVertexBuffer:b offset:0 atIndex:0];
			[n setVertexBuffer:b offset:256 atIndex:1];
			[n setFragmentBytes:bytes length:sizeof bytes atIndex:0];
			[n drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
			[n endEncoding];
		}
#endif
		id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
		[bl copyFromBuffer:b sourceOffset:0 toBuffer:b destinationOffset:4096 size:256];
		[bl endEncoding];
		id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
		NEED([c respondsToSelector:@selector(setImageblockWidth:height:)], "setImageblockWidth:height:");
		[c setComputePipelineState:cs];
		[c setImageblockWidth:16 height:16];
		[c setBuffer:b offset:0 atIndex:0];
		[c setBytes:bytes length:sizeof bytes atIndex:1];
		[c dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
#if RELISH_INDIRECT
		[c dispatchThreadgroupsWithIndirectBuffer:b indirectBufferOffset:8192 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
#endif
		[c endEncoding];
#if RELISH_ARGBUF
		{
			NSData *af = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"argbuf.metallib"]];
			dispatch_data_t ad = dispatch_data_create(af.bytes, af.length, nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
			id<MTLDevice> apple = MTLCreateSystemDefaultDevice();
			id<MTLLibrary> ours = [d newLibraryWithData:ad error:&e], theirs = [apple newLibraryWithData:ad error:&e];
			const NSUInteger consts[] = {0, 2, 8, 9};
			struct { NSString *f; NSUInteger set, nconst, buffer; } fs[] = {{@"f_args", 0, 4, 7}, {@"k_args", 2, 4, 7}, {@"v_args", 3, 0, 2}, {@"k_plain", 0, 0, 3}, {@"k_nested", 0, 0, 8}};
			for (auto &f : fs) {
				const std::string a = layout(d, [[ours newFunctionWithName:f.f] newArgumentEncoderWithBufferIndex:f.set], f.nconst, consts, f.buffer);
				const std::string b = layout(apple, [[theirs newFunctionWithName:f.f] newArgumentEncoderWithBufferIndex:f.set], f.nconst, consts, f.buffer);
				if (a != b) printf("ours   %s\nApple's %s\n", a.c_str(), b.c_str());
				NEED(a == b, "argument encoder of %s as Apple's: %s", f.f.UTF8String, a.c_str());
			}
			NSArray *list = @[argument(5, MTLDataTypeFloat3, 0), argument(0, MTLDataTypeTexture, 2), argument(3, MTLDataTypePointer, 0), argument(4, MTLDataTypeHalf, 0), argument(6, MTLDataTypeFloat4x4, 0)];
			const NSUInteger lc[] = {4, 5, 6};
			const std::string a = layout(d, [d newArgumentEncoderWithArguments:list], 3, lc, 3), b = layout(apple, [apple newArgumentEncoderWithArguments:list], 3, lc, 3);
			if (a != b) printf("ours   %s\nApple's %s\n", a.c_str(), b.c_str());
			NEED(a == b, "an encoder made of descriptors as Apple's: %s", a.c_str());
			id<MTLFunction> kf = [ours newFunctionWithName:@"k_plain"];
			id<MTLComputePipelineState> kp = [d newComputePipelineStateWithFunction:kf error:&e];
			id<MTLArgumentEncoder> ae = [kf newArgumentEncoderWithBufferIndex:0];
			id<MTLBuffer> ab = [d newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
			[ae setArgumentBuffer:ab offset:0];
			[ae setTexture:t atIndex:0];
			[ae setSamplerState:[d newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]] atIndex:1];
			[ae setBuffer:b2 offset:0 atIndex:2];
			[ae setBuffer:b2 offset:4096 atIndex:3];
			id<MTLComputeCommandEncoder> kc = [cb computeCommandEncoder];
			[kc setComputePipelineState:kp];
			[kc setBuffer:ab offset:0 atIndex:0];
			[kc setBuffer:b2 offset:8192 atIndex:1];
			[kc useResource:b2 usage:MTLResourceUsageRead | MTLResourceUsageWrite];
			[kc dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
			[kc endEncoding];
			NEED(kp, "a dispatch that reads an argument buffer");
		}
#endif
		__block bool handler = false;
		[cb addCompletedHandler:^(id<MTLCommandBuffer>) { handler = true; }];
		[cb commit];
		[cb waitUntilCompleted];
		NEED(cb.status == MTLCommandBufferStatusCompleted && !cb.error, "command buffer, status %lu %s", (unsigned long)cb.status, cb.error.localizedDescription.UTF8String ?: "");
		usleep(100000);
		NEED(handler, "completed handler");
	}
	printf("PASS\n");
	return 0;
}
