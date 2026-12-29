// kernels WORK/PREFIX PER_LIBRARY [STEP] < LIBRARIES (integers are 1 to 4 times STEP: 16 keeps pitches aligned): kernels of this Mac's own Metal libraries that use nothing but buffers and need no constants, run twice on its GPU
// over made-up typed inputs (64 threads, groups of 16). WORK/N.job: library, function, then INDEX STRIDE LETTERS a buffer (f float, e half, i 4, h 2, b 1 byte, by offset);
// N.in and N.metal: the buffers before and after, 64 KB each. Apple's code stays where it is. SPDX-License-Identifier: MIT
#import <Metal/Metal.h>
#define BYTES 65536
static uint32_t seed; static uint32_t rnd(void) { seed = seed * 1664525u + 1013904223u; return seed >> 8; }
static float frnd(void) { const uint32_t r = rnd() % 100; const float u = (rnd() & 0xffff) / 65536.0f; return r < 15 ? (r % 3) * 0.5f : r < 35 ? u * 3 - 1.5f : 0.02f + u; }
// a type's letters by offset; NO: something that cannot be made (a pointer, a texture)
static BOOL letters(MTLDataType t, MTLStructType *st, MTLArrayType *ar, char *l, NSUInteger at, NSUInteger end) {
	if (t == MTLDataTypeStruct) { if (!st) return NO; for (MTLStructMember *m in st.members) if (!letters(m.dataType, m.structType, m.arrayType, l, at + m.offset, end)) return NO; return YES; }
	if (t == MTLDataTypeArray) { if (!ar) return NO; for (NSUInteger i = 0; i < ar.arrayLength; i++) if (!letters(ar.elementType, ar.elementStructType, ar.elementArrayType, l, at + i * ar.stride, end)) return NO; return YES; }
	char c; int size, n;
	if (t >= MTLDataTypeFloat && t <= MTLDataTypeFloat4) c = 'f', size = 4, n = (int)(t - MTLDataTypeFloat) + 1;
	else if (t >= MTLDataTypeFloat2x2 && t <= MTLDataTypeFloat4x4) { const int k = (int)(t - MTLDataTypeFloat2x2), rows = k % 3 + 2; c = 'f', size = 4, n = (k / 3 + 2) * (rows == 3 ? 4 : rows); }
	else if (t >= MTLDataTypeHalf && t <= MTLDataTypeHalf4) c = 'e', size = 2, n = (int)(t - MTLDataTypeHalf) + 1;
	else if (t >= MTLDataTypeHalf2x2 && t <= MTLDataTypeHalf4x4) { const int k = (int)(t - MTLDataTypeHalf2x2), rows = k % 3 + 2; c = 'e', size = 2, n = (k / 3 + 2) * (rows == 3 ? 4 : rows); }
	else if (t >= MTLDataTypeInt && t <= MTLDataTypeInt4) c = 'i', size = 4, n = (int)(t - MTLDataTypeInt) + 1;
	else if (t >= MTLDataTypeUInt && t <= MTLDataTypeUInt4) c = 'i', size = 4, n = (int)(t - MTLDataTypeUInt) + 1;
	else if (t >= MTLDataTypeShort && t <= MTLDataTypeShort4) c = 'h', size = 2, n = (int)(t - MTLDataTypeShort) + 1;
	else if (t >= MTLDataTypeUShort && t <= MTLDataTypeUShort4) c = 'h', size = 2, n = (int)(t - MTLDataTypeUShort) + 1;
	else if (t >= MTLDataTypeChar && t <= MTLDataTypeChar4) c = 'b', size = 1, n = (int)(t - MTLDataTypeChar) + 1;
	else if (t >= MTLDataTypeUChar && t <= MTLDataTypeUChar4) c = 'b', size = 1, n = (int)(t - MTLDataTypeUChar) + 1;
	else if (t >= MTLDataTypeBool && t <= MTLDataTypeBool4) c = 'b', size = 1, n = (int)(t - MTLDataTypeBool) + 1;
	else return NO;
	for (int i = 0; i < n; i++) if (at + (i + 1) * size <= end) l[at + i * size] = c;
	return YES;
}
int main(int argc, char **argv) { @autoreleasepool {
	id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; const int per = atoi(argv[2]), step = argc > 3 ? atoi(argv[3]) : 1; int made = 0, looked = 0, racy = 0, failed = 0, other = 0; char path[2000]; NSMutableSet *seen = [NSMutableSet new];
	while (fgets(path, sizeof path, stdin)) @autoreleasepool {
		path[strcspn(path, "\n")] = 0; NSError *e; id<MTLLibrary> lib = [d newLibraryWithURL:[NSURL fileURLWithPath:@(path)] error:&e]; if (!lib) continue; int here = 0, tried = 0;
		for (NSString *name in [lib.functionNames sortedArrayUsingSelector:@selector(compare:)]) @autoreleasepool {
			if (here >= per || tried >= per * 6) break;
			if ([seen containsObject:name]) continue; [seen addObject:name];
			id<MTLFunction> f = [lib newFunctionWithName:name]; if (!f || f.functionType != MTLFunctionTypeKernel || f.functionConstantsDictionary.count) continue;
			tried++; looked++; MTLComputePipelineReflection *r = nil; id<MTLComputePipelineState> ps = [d newComputePipelineStateWithFunction:f options:MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo reflection:&r error:&e]; if (!ps || ps.maxTotalThreadsPerThreadgroup < 16) { other++; continue; }
			NSMutableString *job = [NSMutableString stringWithFormat:@"%s\n%@\n", path, name]; NSMutableArray<NSNumber *> *at = [NSMutableArray new]; NSMutableArray<id<MTLBuffer>> *b = [NSMutableArray new]; BOOL ok = r.bindings.count > 0; seed = (uint32_t)name.hash;
			for (id<MTLBinding> x in r.bindings) {
				id<MTLBufferBinding> bb = (id<MTLBufferBinding>)x; if (x.type != MTLBindingTypeBuffer) { ok = NO; break; }
				const NSUInteger stride = bb.bufferDataSize; if (!stride || stride > BYTES) { ok = NO; break; }
				char *l = calloc(1, stride + 1); memset(l, '.', stride); MTLPointerType *p = bb.bufferPointerType;
				ok = letters(p ? p.elementType : bb.bufferDataType, p ? p.elementStructType : bb.bufferStructType, p ? p.elementArrayType : nil, l, 0, stride) && strspn(l, ".") < stride; if (!ok) { free(l); break; }
				id<MTLBuffer> m = [d newBufferWithLength:BYTES options:0]; uint8_t *c = m.contents;
				for (NSUInteger o = 0; o + stride <= BYTES; o += stride) for (NSUInteger i = 0; i < stride; i++) switch (l[i]) {
					case 'f': { float v = frnd(); memcpy(c + o + i, &v, 4); break; } case 'e': { __fp16 v = frnd(); memcpy(c + o + i, &v, 2); break; }
					case 'i': { uint32_t v = (1 + rnd() % 4) * step; memcpy(c + o + i, &v, 4); break; } case 'h': { uint16_t v = (1 + rnd() % 4) * step; memcpy(c + o + i, &v, 2); break; } case 'b': c[o + i] = rnd() % 2; break; }
				[job appendFormat:@"%lu %lu %s\n", (unsigned long)x.index, (unsigned long)stride, l]; free(l); [at addObject:@(x.index)]; [b addObject:m];
			}
			if (!ok) { other++; continue; }
			NSMutableData *in = [NSMutableData new], *out[2] = {[NSMutableData new], [NSMutableData new]}; for (id<MTLBuffer> m in b) [in appendBytes:m.contents length:BYTES];
			for (int k = 0; k < 2 && ok; k++) {
				for (NSUInteger i = 0; i < b.count; i++) memcpy(b[i].contents, (char *)in.bytes + i * BYTES, BYTES);
				id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder]; [c setComputePipelineState:ps]; for (NSUInteger i = 0; i < b.count; i++) [c setBuffer:b[i] offset:0 atIndex:at[i].intValue];
				[c dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)]; [c endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (cb.error) ok = NO; for (id<MTLBuffer> m in b) [out[k] appendBytes:m.contents length:BYTES];
			}
			if (!ok) { failed++; continue; } if (![out[0] isEqual:out[1]]) { racy++; continue; }
			NSString *n = [NSString stringWithFormat:@"%s-%05d", argv[1], made++]; here++; [job writeToFile:[n stringByAppendingString:@".job"] atomically:NO encoding:NSUTF8StringEncoding error:nil]; [in writeToFile:[n stringByAppendingString:@".in"] atomically:NO]; [out[0] writeToFile:[n stringByAppendingString:@".metal"] atomically:NO];
		}
	}
	if (looked) printf("%d kernels looked at: %d jobs; %d use more than buffers, %d give different results twice, %d end with an error\n", looked, made, other, racy, failed); return 0;
} }
