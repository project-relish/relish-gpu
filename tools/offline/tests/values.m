// values TEST.test OUT.bin: the kernel of a relish-offline test on this Mac's GPU, with the buffers relish-offline run gives it.
// Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
#import <Metal/Metal.h>
static NSString *base;
static id<MTLFunction> function(id<MTLDevice> d, NSString *file, NSString *name, NSString *as, NSArray *consts) {
	NSError *e = nil;
	id<MTLLibrary> l = [d newLibraryWithURL:[NSURL fileURLWithPath:[base stringByAppendingPathComponent:file]] error:&e];
	MTLFunctionDescriptor *fd = [MTLFunctionDescriptor functionDescriptor];
	fd.name = name;
	fd.specializedName = as;
	MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
	for (NSArray *c in consts) {
		unsigned long long bits = strtoull([c[1] UTF8String], NULL, 16);
		// (the tests' constant 0 is an int, 1 a float)
		[v setConstantValue:&bits type:[c[0] intValue] == 1 ? MTLDataTypeFloat : MTLDataTypeInt atIndex:[c[0] intValue]];
	}
	fd.constantValues = v;
	id<MTLFunction> f = [l newFunctionWithDescriptor:fd error:&e];
	if (!f) { fprintf(stderr, "%s: %s\n", name.UTF8String, e.description.UTF8String); exit(1); }
	return f;
}
int main(int argc, char **argv) { @autoreleasepool {
	id<MTLDevice> d = MTLCreateSystemDefaultDevice();
	NSError *e = nil;
	base = [@(argv[1]) stringByDeletingLastPathComponent];
	NSString *kf = nil, *kn = nil;
	NSMutableArray *kc = [NSMutableArray new], *links = [NSMutableArray new];
	for (NSString *line in [[NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:nil] componentsSeparatedByString:@"\n"]) {
		NSArray *w = [line componentsSeparatedByString:@" "];
		if ([w[0] isEqual:@"cs"]) { kf = w[1]; kn = w[2]; }
		if ([w[0] isEqual:@"const"]) [kc addObject:@[w[2], w[3]]];
		if ([w[0] isEqual:@"link"]) [links addObject:@[w[2], w[3], w[4], [NSMutableArray new]]];
		if ([w[0] isEqual:@"constl"]) [links.lastObject[3] addObject:@[w[2], w[3]]];
	}
	MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
	pd.computeFunction = function(d, kf, kn, nil, kc);
	if (links.count) {
		NSMutableArray *f = [NSMutableArray new];
		for (NSArray *l in links) [f addObject:function(d, l[1], l[2], l[0], l[3])];
		pd.linkedFunctions = [MTLLinkedFunctions new];
		pd.linkedFunctions.privateFunctions = f;
	}
	id<MTLComputePipelineState> p = [d newComputePipelineStateWithDescriptor:pd options:0 reflection:nil error:&e];
	if (!p) { fprintf(stderr, "%s: %s\n", kn.UTF8String, e.description.UTF8String); return 1; }
	id<MTLBuffer> b[4];
	const int n[4] = {64, 64, 4, 4}, at[4] = {0, 1, 2, 20};
	for (int k = 0; k < 4; k++) {
		b[k] = [d newBufferWithLength:n[k] * 16 options:0];
		float *x = b[k].contents;
		for (int i = 0; i < n[k] * 4; i++) x[i] = k >= 2 ? 0.25f * (i + k) : (float)((i * 37 + k) % 101 - 50) / 8;
	}
	id<MTLCommandBuffer> cb = [[d newCommandQueue] commandBuffer];
	id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
	[c setComputePipelineState:p];
	for (int k = 0; k < 4; k++) [c setBuffer:b[k] offset:0 atIndex:at[k]];
	if ([kn isEqualToString:@"groups3"]) for (int k = 0; k < 3; k++) [c setThreadgroupMemoryLength:256 atIndex:k * 2];
	[c dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
	[c endEncoding]; [cb commit]; [cb waitUntilCompleted];
	if (cb.error) { fprintf(stderr, "%s\n", cb.error.description.UTF8String); return 1; }
	return [[NSData dataWithBytes:b[0].contents length:1024] writeToFile:@(argv[2]) atomically:NO] ? 0 : 1;
} }
