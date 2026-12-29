// tess METALLIB OUT: the draws of tess-cases.h by Metal on this Mac. SPDX-License-Identifier: MIT
#import <Metal/Metal.h>
#include "tess-cases.h"
int main(int argc, char **argv) { @autoreleasepool {
	id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError *e;
	id<MTLLibrary> l = [d newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&e]; id<MTLCommandQueue> q = [d newCommandQueue];
	MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:16 height:16 mipmapped:NO]; td.usage = MTLTextureUsageRenderTarget;
	id<MTLTexture> t = [d newTextureWithDescriptor:td];
	id<MTLBuffer> fac = [d newBufferWithLength:4096 options:0], quadfac = [d newBufferWithLength:4096 options:0], pi = [d newBufferWithLength:256 options:0], ci[2] = {[d newBufferWithLength:1024 options:0], [d newBufferWithLength:1024 options:0]}, at[5];
	for (int i = 0; i < 256; i++) { for (int j = 0; j < 4; j++) ((__fp16 *)fac.contents)[i * 4 + j] = tess_factor(i); for (int j = 0; j < 6; j++) ((__fp16 *)quadfac.contents)[i * 6 + j] = tess_factor(i);
		((uint16_t *)ci[0].contents)[i] = tess_point_index(i); ((uint32_t *)ci[1].contents)[i] = tess_point_index(i); if (i < 64) ((uint32_t *)pi.contents)[i] = tess_patch_index(i); }
	for (int b = 0; b < 5; b++) { at[b] = [d newBufferWithLength:4096 options:0]; for (int i = 0; i < 4096; i++) ((uint8_t *)at[b].contents)[i] = tess_byte(b, i); }
	FILE *out = fopen(argv[2], "wb");
	for (int k = 0; k < TESS_CASES; k++) @autoreleasepool {
		const struct tess_case c = tess_case(k); const NSUInteger points = c.quad ? 4 : 3;
		MTLRenderPipelineDescriptor *p = [MTLRenderPipelineDescriptor new]; p.vertexFunction = [l newFunctionWithName:c.quad ? @"v_quad" : @"v_tri"]; p.fragmentFunction = [l newFunctionWithName:@"f_patch"]; p.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
		MTLVertexDescriptor *v = [MTLVertexDescriptor new]; const unsigned f[5] = {c.fa, c.fu, c.fs, 31, 25};
		for (int i = 0; i < 5; i++) { v.attributes[i].format = f[i]; v.attributes[i].bufferIndex = 5 + i; v.attributes[i].offset = 4; v.layouts[5 + i].stride = 24;
			v.layouts[5 + i].stepFunction = i < 3 ? MTLVertexStepFunctionPerPatchControlPoint : i == 3 ? MTLVertexStepFunctionPerPatch : MTLVertexStepFunctionPerInstance; v.layouts[5 + i].stepRate = i == 4 ? c.rate : 1; }
		p.vertexDescriptor = v; p.tessellationFactorStepFunction = c.factor_step; p.tessellationPartitionMode = c.partition; p.maxTessellationFactor = 16; p.tessellationFactorScaleEnabled = c.scale != 0;
		p.tessellationControlPointIndexType = c.index_bytes / 2;
		id<MTLRenderPipelineState> ps = [d newRenderPipelineStateWithDescriptor:p error:&e]; if (!ps) { fprintf(stderr, "case %d (formats %u %u %u): %s\n", k, c.fa, c.fu, c.fs, e.description.UTF8String); }
		id<MTLBuffer> r = [d newBufferWithLength:TESS_RECORDS * 128 options:0];
		if (ps) {
			id<MTLCommandBuffer> cb = [q commandBuffer]; MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new]; rp.colorAttachments[0].texture = t; rp.colorAttachments[0].loadAction = MTLLoadActionClear;
			id<MTLRenderCommandEncoder> en = [cb renderCommandEncoderWithDescriptor:rp]; [en setRenderPipelineState:ps]; [en setVertexBuffer:r offset:0 atIndex:0]; for (int i = 0; i < 5; i++) [en setVertexBuffer:at[i] offset:0 atIndex:5 + i];
			[en setTessellationFactorBuffer:c.quad ? quadfac : fac offset:0 instanceStride:c.stride]; if (c.scale) [en setTessellationFactorScale:c.scale];
			if (c.index_bytes) [en drawIndexedPatches:points patchStart:c.start patchCount:c.count patchIndexBuffer:c.patch_indices ? pi : nil patchIndexBufferOffset:0 controlPointIndexBuffer:ci[c.index_bytes / 4] controlPointIndexBufferOffset:0 instanceCount:c.instances baseInstance:c.base];
			else [en drawPatches:points patchStart:c.start patchCount:c.count patchIndexBuffer:c.patch_indices ? pi : nil patchIndexBufferOffset:0 instanceCount:c.instances baseInstance:c.base];
			[en endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (cb.error) { fprintf(stderr, "case %d: %s\n", k, cb.error.description.UTF8String); return 1; }
		}
		fwrite(r.contents, 128, TESS_RECORDS, out);
	}
	return fclose(out);
} }
