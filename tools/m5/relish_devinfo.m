// relish-devinfo: what the default Metal device answers, one "selector(arg) = value" line each, so the stock driver
// (RELISH_METAL=0) and relish-metal (RELISH_METAL=1) can be compared line by line. Read-only, re-runnable.
//   RELISH_METAL=0 ~/relish-devinfo > /tmp/devinfo-stock.txt; RELISH_METAL=1 ~/relish-devinfo > /tmp/devinfo-relish.txt
// MIT, Project Relish.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>

static void ask(id dev, const char *name, long long arg, BOOL has_arg) {
    SEL sel = sel_registerName(name);
    if (![dev respondsToSelector:sel]) {
        printf("%s = (no such selector)\n", name);
        return;
    }
    NSMethodSignature *sig = [dev methodSignatureForSelector:sel];
    if (!sig || sig.numberOfArguments != (has_arg ? 3u : 2u)) {
        printf("%s = (unexpected arguments)\n", name);
        return;
    }
    const char *rt = sig.methodReturnType;
    NSInvocation *inv = [NSInvocation invocationWithMethodSignature:sig];
    inv.selector = sel;
    inv.target = dev;
    if (has_arg) {
        const char *at = [sig getArgumentTypeAtIndex:2];
        if (at[0] == 'q' || at[0] == 'Q' || at[0] == 'l' || at[0] == 'L') {
            long long v = arg;
            [inv setArgument:&v atIndex:2];
        } else if (at[0] == 'i' || at[0] == 'I') {
            int v = (int)arg;
            [inv setArgument:&v atIndex:2];
        } else {
            printf("%s(%lld) = (argument type %s)\n", name, arg, at);
            return;
        }
    }
    @try {
        [inv invoke];
    } @catch (NSException *e) {
        printf("%s = (exception %s)\n", name, e.reason.UTF8String);
        return;
    }
    unsigned long long v = 0;
    switch (rt[0]) {
    case 'B': case 'c': case 'C': { unsigned char b = 0; [inv getReturnValue:&b]; v = b; break; }
    case 'i': case 'I': { unsigned int u = 0; [inv getReturnValue:&u]; v = u; break; }
    case 'q': case 'Q': case 'l': case 'L': [inv getReturnValue:&v]; break;
    case '{': {
        if (strncmp(rt, "{?=QQQ}", 7) == 0 || strstr(rt, "MTLSize")) {
            MTLSize s; [inv getReturnValue:&s];
            printf("%s = {%lu, %lu, %lu}\n", name, (unsigned long)s.width, (unsigned long)s.height, (unsigned long)s.depth);
        } else printf("%s = (struct %s)\n", name, rt);
        return;
    }
    case '@': { id o = nil; [inv getReturnValue:&o]; printf("%s = %s\n", name, o ? [[o description] UTF8String] : "nil"); return; }
    default: printf("%s = (return type %s)\n", name, rt); return;
    }
    if (has_arg) printf("%s(%lld) = %llu\n", name, arg, v);
    else printf("%s = %llu\n", name, v);
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("no Metal device\n"); return 1; }
        printf("class = %s\nname = %s\n", class_getName([(id)dev class]), dev.name.UTF8String);
        const char *plain[] = {
            "gpuCoreCount", "maxVertexAmplificationCount", "deviceLinearTextureAlignmentBytes",
            "deviceLinearReadOnlyTextureAlignmentBytes", "linearTextureAlignmentBytes", "iosurfaceTextureAlignmentBytes",
            "iosurfaceReadOnlyTextureAlignmentBytes", "maxVertexBuffers", "maxFragmentBuffers", "maxComputeBuffers",
            "maxTileBuffers", "maxVertexTextures", "maxFragmentTextures", "maxComputeTextures", "maxTileTextures",
            "maxVertexSamplers", "maxFragmentSamplers", "maxComputeSamplers", "maxTileSamplers",
            "maxComputeLocalMemorySizes", "maxComputeThreadgroupMemory", "maxComputeThreadgroupMemoryAlignmentBytes",
            "maxPredicatedNestingDepth", "maxRasterizationRateLayerCount", "maxTextureWidth2D", "maxTextureHeight2D",
            "maxTextureLayers", "maxTotalComputeThreadsPerThreadgroup", "maxViewportCount", "maxColorAttachments",
            "minConstantBufferAlignmentBytes", "maxThreadgroupMemoryLength", "maxThreadsPerThreadgroup",
            "maxBufferLength", "maxArgumentBufferSamplerCount", "recommendedMaxWorkingSetSize", "hasUnifiedMemory",
            "isLowPower", "isHeadless", "isRemovable", "location", "registryID", "argumentBuffersSupport",
            "readWriteTextureSupport", "areRasterOrderGroupsSupported", "supportsRasterOrderGroups",
            "areProgrammableSamplePositionsSupported", "supportsProgrammableSamplePositions",
            "isDepth24Stencil8PixelFormatSupported", "isFramebufferReadSupported", "isLargeMRTSupported",
            "isRGB10A2GammaSupported", "supports32BitFloatFiltering", "supports32BitMSAA", "supportsBCTextureCompression",
            "supportsQueryTextureLOD", "supportsPullModelInterpolation", "supportsShaderBarycentricCoordinates",
            "supportsBufferWithAddressRanges", "supportsBufferWithIOSurface", "supportsCommandBufferJump",
            "supportsComputeCompressedTextureWrite", "supportsConditionalLoadStore", "supportsDynamicAttributeStride",
            "supportsExtendedXR10Formats", "supportsFloat16BCubicFiltering", "supportsHeapWithAddressRanges",
            "supportsImageBlocks", "supportsMemoryOrderAtomics", "supportsMemorylessRenderTargets",
            "supportsNativeHardwareFP16", "supportsNonSquareTileShaders", "supportsResourceDetachBacking",
            "supportsSIMDGroup", "supportsSIMDReduction", "supportsSIMDShuffleAndFill", "supportsSamplerReductionMode",
            "supportsSharedTextureHandles", "supportsTexture2DMultisampleArray", "supportsTileShaders",
            "supportsYCBCRFormats12", "supportsYCBCRPackedFormats12", "supportsRaytracing", "supportsFunctionPointers",
            "supportsDynamicLibraries", "supportsRenderDynamicLibraries", "supportsPrimitiveMotionBlur",
            "sparseTileSizeInBytes", "supportsCounterSampling:",
        };
        for (size_t i = 0; i < sizeof(plain) / sizeof(plain[0]); i++)
            if (!strchr(plain[i], ':')) ask(dev, plain[i], 0, NO);
        long long fam[] = {1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 2001, 2002, 3001, 3002, 3003, 5001, -1009};
        for (size_t i = 0; i < sizeof(fam) / sizeof(fam[0]); i++) ask(dev, "supportsFamily:", fam[i], YES);
        long long pf[] = {10, 25, 55, 70, 71, 80, 81, 90, 94, 110, 115, 125, 252, 253, 255, 260};
        for (size_t i = 0; i < sizeof(pf) / sizeof(pf[0]); i++) ask(dev, "minimumLinearTextureAlignmentForPixelFormat:", pf[i], YES);
        for (long long n = 1; n <= 8; n *= 2) ask(dev, "supportsTextureSampleCount:", n, YES);
        for (long long n = 0; n <= 5; n++) ask(dev, "supportsPrimitiveType:", n, YES);
        for (long long n = 0; n <= 2; n++) ask(dev, "supportsTextureWriteRoundingMode:", n, YES);
    }
    return 0;
}
