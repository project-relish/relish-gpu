// Runs every kernel of a library over 32 threads and prints the results (simd.sh). Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
#import <Metal/Metal.h>
int main(int c, char **v) { @autoreleasepool {
 id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError *e = nil;
 id<MTLLibrary> l = [d newLibraryWithURL:[NSURL fileURLWithPath:@(v[1])] error:&e]; if (!l) { NSLog(@"%@", e); return 1; }
 printf("%s\n", d.name.UTF8String);
 id<MTLCommandQueue> q = [d newCommandQueue];
 for (NSString *n in [l.functionNames sortedArrayUsingSelector:@selector(compare:)]) {
  id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[l newFunctionWithName:n] error:&e]; if (!p) { NSLog(@"%@ %@", n, e); continue; }
  id<MTLBuffer> b = [d newBufferWithLength:256 options:0]; id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> x = [cb computeCommandEncoder];
  [x setComputePipelineState:p]; [x setBuffer:b offset:0 atIndex:0]; unsigned short dm[2] = {3, 8}; [x setBytes:dm length:4 atIndex:1];
  [x dispatchThreads:MTLSizeMake(32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)]; [x endEncoding]; [cb commit]; [cb waitUntilCompleted];
  unsigned short *o = b.contents; printf("%-12s", n.UTF8String); for (int i = 0; i < 32; i++) printf(" %d", o[i]); printf("\n"); } } }
