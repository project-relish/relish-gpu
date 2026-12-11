/*
 * M4 baseline: CPU cost of Metal calls on the phone's current stack (NativeAdrenoMetal -> metal2vulkan -> Turnip), to
 * compare with the native driver later. Uses the system Metal API only; run it on the phone (no Xcode project needed).
 *   ./metalbench [dispatches] [per-command-buffer]      default 2000 dispatches, 100 per command buffer
 * Measures, with mach_absolute_time on the calling thread:
 *   encode   CPU time per dispatchThreads (setComputePipelineState + setBuffer + dispatch), averaged
 *   commit   CPU time per commit
 *   wait     wall time per waitUntilCompleted
 *   total    wall time for everything, and dispatches per second
 * The kernel is the M3 fill kernel compiled from source at run time (MTLDevice newLibraryWithSource), so this also
 * reports the first-compile time. Checks the last buffer's contents. Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>

static double ns(uint64_t t)
{
    static mach_timebase_info_data_t tb;
    if (!tb.denom)
        mach_timebase_info(&tb);
    return (double)t * tb.numer / tb.denom;
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        setvbuf(stdout, NULL, _IONBF, 0);
        unsigned total = argc > 1 ? (unsigned)strtoul(argv[1], NULL, 0) : 2000;
        unsigned per_cb = argc > 2 ? (unsigned)strtoul(argv[2], NULL, 0) : 100;
        if (!total) total = 2000;
        if (!per_cb) per_cb = 100;
        const NSUInteger n = 4096;

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "metalbench: no Metal device\n");
            return 1;
        }
        printf("metalbench: device %s\n", device.name.UTF8String);

        NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                         "kernel void fill(device uint *out [[buffer(0)]], constant uint &base [[buffer(1)]],"
                         " uint id [[thread_position_in_grid]]) { out[id] = base + id; }\n";
        NSError *err = nil;
        uint64_t c0 = mach_absolute_time();
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
        id<MTLFunction> fn = [lib newFunctionWithName:@"fill"];
        id<MTLComputePipelineState> pso = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
        uint64_t c1 = mach_absolute_time();
        if (!pso) {
            fprintf(stderr, "metalbench: pipeline: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        printf("metalbench: library + pipeline: %.2f ms\n", ns(c1 - c0) / 1e6);

        id<MTLBuffer> buf = [device newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> queue = [device newCommandQueue];

        double encode = 0, commit = 0, wait = 0;
        unsigned done = 0, cbs = 0;
        uint64_t t0 = mach_absolute_time();
        while (done < total) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            unsigned this_cb = MIN(per_cb, total - done);
            uint64_t e0 = mach_absolute_time();
            for (unsigned i = 0; i < this_cb; i++) {
                uint32_t base = 0xcafe0000u;
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf offset:0 atIndex:0];
                [enc setBytes:&base length:4 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            [enc endEncoding];
            uint64_t e1 = mach_absolute_time();
            [cb commit];
            uint64_t e2 = mach_absolute_time();
            [cb waitUntilCompleted];
            uint64_t e3 = mach_absolute_time();
            if (cb.status != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "metalbench: command buffer %u failed: %s\n", cbs, cb.error.localizedDescription.UTF8String);
                return 1;
            }
            encode += ns(e1 - e0);
            commit += ns(e2 - e1);
            wait += ns(e3 - e2);
            done += this_cb;
            cbs++;
        }
        uint64_t t1 = mach_absolute_time();

        const uint32_t *p = buf.contents;
        unsigned good = 0;
        for (NSUInteger i = 0; i < n; i++)
            good += p[i] == 0xcafe0000u + i;
        printf("metalbench: %u dispatches in %u command buffers\n", total, cbs);
        printf("metalbench: encode %.2f us per dispatch (CPU)\n", encode / total / 1e3);
        printf("metalbench: commit %.2f us per command buffer (CPU)\n", commit / cbs / 1e3);
        printf("metalbench: wait   %.2f us per command buffer (wall)\n", wait / cbs / 1e3);
        printf("metalbench: total  %.2f ms, %.0f dispatches/s\n", ns(t1 - t0) / 1e6, total / (ns(t1 - t0) / 1e9));
        printf("metalbench: result %lu/%lu words right: %s\n", (unsigned long)good, (unsigned long)n,
               good == n ? "PASS" : "FAIL");
        return good == n ? 0 : 1;
    }
}
