/* relish-metalbench: main for the relish-metal crate's check and benchmark (metal/src/bench.rs), and the IOSurface
 * helpers its surface tests use (Rust has no IOSurface bindings here). MIT, Project Relish. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include <CoreFoundation/CoreFoundation.h>
#include <IOSurface/IOSurfaceRef.h>

int relish_metal_main(int argc, const char *const *argv);

/* called from metal/src/bench.rs */
void *rmb_surface_create(uint32_t width, uint32_t height, uint32_t bytes_per_row);
void rmb_surface_info(void *s, uint8_t **base, uint64_t *bytes_per_row, uint64_t *alloc_size, uint64_t *row_alignment,
                      uint32_t *id);
int rmb_surface_lock(void *s, bool read_only);
int rmb_surface_unlock(void *s, bool read_only);
void rmb_surface_release(void *s);

static void
put(CFMutableDictionaryRef d, CFStringRef key, int64_t value)
{
   CFNumberRef n = CFNumberCreate(NULL, kCFNumberSInt64Type, &value);
   CFDictionarySetValue(d, key, n);
   CFRelease(n);
}

/* A BGRA ('BGRA', 4 bytes a pixel) surface; bytes_per_row 0 lets IOSurface choose. NULL on failure. */
void *
rmb_surface_create(uint32_t width, uint32_t height, uint32_t bytes_per_row)
{
   CFMutableDictionaryRef d =
      CFDictionaryCreateMutable(NULL, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
   put(d, kIOSurfaceWidth, width);
   put(d, kIOSurfaceHeight, height);
   put(d, kIOSurfaceBytesPerElement, 4);
   put(d, kIOSurfacePixelFormat, 0x42475241); /* 'BGRA' */
   if (bytes_per_row)
      put(d, kIOSurfaceBytesPerRow, bytes_per_row);
   IOSurfaceRef s = IOSurfaceCreate(d);
   CFRelease(d);
   return (void *)s;
}

/* its memory (the base address is valid while the surface lives; IOSurface maps it at creation for its creator) */
void
rmb_surface_info(void *s, uint8_t **base, uint64_t *bytes_per_row, uint64_t *alloc_size, uint64_t *row_alignment,
                 uint32_t *id)
{
   IOSurfaceRef sf = (IOSurfaceRef)s;
   *base = (uint8_t *)IOSurfaceGetBaseAddress(sf);
   *bytes_per_row = IOSurfaceGetBytesPerRow(sf);
   *alloc_size = IOSurfaceGetAllocSize(sf);
   *row_alignment = IOSurfaceGetPropertyAlignment(kIOSurfaceBytesPerRow);
   *id = IOSurfaceGetID(sf);
}

int
rmb_surface_lock(void *s, bool read_only)
{
   return IOSurfaceLock((IOSurfaceRef)s, read_only ? kIOSurfaceLockReadOnly : 0, NULL);
}

int
rmb_surface_unlock(void *s, bool read_only)
{
   return IOSurfaceUnlock((IOSurfaceRef)s, read_only ? kIOSurfaceLockReadOnly : 0, NULL);
}

void
rmb_surface_release(void *s)
{
   if (s)
      CFRelease((IOSurfaceRef)s);
}

int
main(int argc, char **argv)
{
   setvbuf(stdout, NULL, _IONBF, 0);
   return relish_metal_main(argc, (const char *const *)argv);
}
