/*
 * 406: argument encoders for UniXNU's frontend, which has none: -[MTLFunction newArgumentEncoderWithBufferIndex:], -[MTLDevice
 * newArgumentEncoderWithArguments:], and `gpuResourceID` of textures and samplers. An encoder writes eight bytes a resource (a buffer's
 * gpuAddress with the offset, else the resource's ID) and hands out the place of a constant; metal/src/argbuf.rs reads them when a draw is
 * recorded. Where a member lies comes from the function's reflection, or from the argument descriptors, laid out one after the other.
 * RELISH_ARGBUF=0 (flags.sh) leaves it out. Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include "relish_flags.h"
#if RELISH_ARGBUF

extern uint64_t nmb_texture_resource_id(const void *);
extern uint64_t nmb_sampler_resource_id(const void *);
extern void *nmb_function_reflection(const void *);
extern const char *nmb_reflection_json(const void *);
extern void nmb_reflection_release(void *);

/* where the member at an argument index lies; each element of an array has an index of its own */
@interface RelishArgument : NSObject {
@public
	NSUInteger offset;
	BOOL constant;
	NSDictionary *nested; /* another argument buffer's struct */
}
@end
@implementation RelishArgument
@end

@interface RelishArgumentEncoder : NSObject {
	id _device;
	NSDictionary<NSNumber *, RelishArgument *> *_at;
	NSUInteger _length, _alignment, _base;
	id<MTLBuffer> _buffer;
}
@property(copy, atomic) NSString *label;
@end

static NSUInteger number(NSDictionary *d, NSString *k) { return [d[k] unsignedIntegerValue]; }

/* MTLDataType: size and alignment of a constant (0: not one) */
static NSUInteger constant_size(NSUInteger t, NSUInteger *align)
{
	static const struct { uint8_t first, count, size; } rows[] = {
		{3, 4, 4}, {16, 4, 2}, {29, 4, 4}, {33, 4, 4}, {37, 4, 2}, {41, 4, 2}, {45, 4, 1}, {49, 4, 1}, {53, 4, 1}, {81, 4, 8}, {85, 4, 8}, {121, 4, 2},
	};
	for (size_t i = 0; i < sizeof rows / sizeof *rows; i++)
		if (t >= rows[i].first && t < rows[i].first + rows[i].count) {
			const NSUInteger n = t - rows[i].first + 1, size = rows[i].size * (n == 3 ? 4 : n);
			*align = size;
			return size;
		}
	if ((t >= 7 && t <= 15) || (t >= 20 && t <= 28)) { /* float and half matrices, 2x2 to 4x4: columns by rows */
		const NSUInteger k = t >= 20 ? t - 20 : t - 7, rowsn = k % 3 + 2, col = (rowsn == 3 ? 4 : rowsn) * (t >= 20 ? 2 : 4);
		*align = col;
		return col * (k / 3 + 2);
	}
	return 0;
}

static void collect(NSDictionary *layout, NSUInteger base, NSUInteger first, NSMutableDictionary *at)
{
	for (NSDictionary *m in layout[@"members"]) {
		NSDictionary *array = m[@"array"];
		const NSUInteger type = number(array ?: m, array ? @"elementType" : @"dataType");
		const BOOL resource = type >= 58 && type <= 60;
		const NSUInteger length = array ? number(array, @"length") : 1, ids = array ? MAX(number(array, @"argumentIndexStride"), 1) : 1;
		const NSUInteger step = array ? (resource ? 8 : number(array, @"stride")) : 0;
		NSDictionary *inner = array ? array[@"struct"] : m[@"struct"];
		for (NSUInteger i = 0; i < length; i++) {
			const NSUInteger offset = base + number(m, @"offset") + i * step, index = first + number(m, @"argumentIndex") + i * ids;
			if (type == 1 && inner) { /* a struct of members */
				collect(inner, offset, first + i * ids, at);
				continue;
			}
			RelishArgument *a = [RelishArgument new];
			a->offset = offset;
			a->constant = !resource;
			NSDictionary *p = array ? array[@"pointer"] : m[@"pointer"];
			a->nested = [p[@"argumentBuffer"] boolValue] ? p : nil;
			at[@(index)] = a;
		}
	}
}

@implementation RelishArgumentEncoder
- (instancetype)initWithDevice:(id)device layout:(NSDictionary *)layout length:(NSUInteger)length alignment:(NSUInteger)alignment
{
	NSMutableDictionary *at = [NSMutableDictionary dictionary];
	collect(layout, 0, 0, at);
	return [self initWithDevice:device places:at length:length alignment:alignment];
}
- (instancetype)initWithDevice:(id)device places:(NSDictionary *)at length:(NSUInteger)length alignment:(NSUInteger)alignment
{
	if ((self = [super init])) {
		_device = device;
		_at = at;
		_length = length;
		_alignment = MAX(alignment, 8);
	}
	return self;
}
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)encodedLength { return _length; }
- (NSUInteger)alignment { return _alignment; }
- (void)setArgumentBuffer:(id<MTLBuffer>)b offset:(NSUInteger)offset { _buffer = b; _base = offset; }
- (void)setArgumentBuffer:(id<MTLBuffer>)b startOffset:(NSUInteger)start arrayElement:(NSUInteger)n
{
	const NSUInteger step = (_length + _alignment - 1) / _alignment * _alignment;
	_buffer = b;
	_base = start + n * step;
}
- (void *)place:(NSUInteger)index bytes:(NSUInteger)n constant:(BOOL)constant
{
	RelishArgument *a = _at[@(index)];
	uint8_t *p = _buffer.contents;
	if (!a || !p || a->constant != constant || _base + a->offset + n > _buffer.length)
		return NULL;
	return p + _base + a->offset;
}
- (void)put:(uint64_t)handle at:(NSUInteger)index
{
	void *p = [self place:index bytes:8 constant:NO];
	if (p)
		memcpy(p, &handle, 8);
}
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)offset atIndex:(NSUInteger)index { [self put:b ? b.gpuAddress + offset : 0 at:index]; }
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained [])b offsets:(const NSUInteger[])o withRange:(NSRange)r
{
	for (NSUInteger i = 0; i < r.length; i++)
		[self setBuffer:b[i] offset:o[i] atIndex:r.location + i];
}
- (void)setTexture:(id<MTLTexture>)t atIndex:(NSUInteger)index { [self put:t ? t.gpuResourceID._impl : 0 at:index]; }
- (void)setTextures:(const id<MTLTexture> __unsafe_unretained [])t withRange:(NSRange)r
{
	for (NSUInteger i = 0; i < r.length; i++)
		[self setTexture:t[i] atIndex:r.location + i];
}
- (void)setSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)index { [self put:s ? s.gpuResourceID._impl : 0 at:index]; }
- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])s withRange:(NSRange)r
{
	for (NSUInteger i = 0; i < r.length; i++)
		[self setSamplerState:s[i] atIndex:r.location + i];
}
- (void *)constantDataAtIndex:(NSUInteger)index { return [self place:index bytes:1 constant:YES]; }
- (id<MTLArgumentEncoder>)newArgumentEncoderForBufferAtIndex:(NSUInteger)index
{
	RelishArgument *a = _at[@(index)];
	if (!a || !a->nested)
		return nil;
	return (id)[[RelishArgumentEncoder alloc] initWithDevice:_device layout:a->nested[@"struct"] length:number(a->nested, @"size")
	                                               alignment:number(a->nested, @"alignment")];
}
@end

static void *handle_of(id object) { return ((void *(*)(id, SEL))objc_msgSend)(object, sel_registerName("handle")); }
static MTLResourceID texture_id(id self, SEL cmd) { (void)cmd; return (MTLResourceID){nmb_texture_resource_id(handle_of(self))}; }
static MTLResourceID sampler_id(id self, SEL cmd) { (void)cmd; return (MTLResourceID){nmb_sampler_resource_id(handle_of(self))}; }

/* (methods named new...: what they return is the caller's to release) */
static NS_RETURNS_RETAINED id function_encoder(id self, SEL cmd, NSUInteger index)
{
	(void)cmd;
	void *r = nmb_function_reflection(handle_of(self));
	const char *text = r ? nmb_reflection_json(r) : NULL;
	NSDictionary *json = text ? [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:text length:strlen(text)] options:0 error:nil] : nil;
	nmb_reflection_release(r);
	for (NSDictionary *b in json[@"bindings"])
		if (number(b, @"type") == 0 && number(b, @"index") == index && b[@"buffer"][@"struct"])
			return [[RelishArgumentEncoder alloc] initWithDevice:[(id)self device] layout:b[@"buffer"][@"struct"]
			                                              length:number(b[@"buffer"], @"size") alignment:number(b[@"buffer"], @"alignment")];
	return nil;
}
static NS_RETURNS_RETAINED id function_encoder_reflecting(id self, SEL cmd, NSUInteger index, id __autoreleasing *reflection)
{
	if (reflection)
		*reflection = nil;
	return function_encoder(self, cmd, index);
}

static NS_RETURNS_RETAINED id device_encoder(id self, SEL cmd, NSArray<MTLArgumentDescriptor *> *list)
{
	(void)cmd;
	NSMutableDictionary *at = [NSMutableDictionary dictionary];
	NSUInteger end = 0, most = 8;
	for (MTLArgumentDescriptor *d in list) { /* in the order given, not by index: as Apple's does (plugin_smoke.mm) */

		const NSUInteger type = d.dataType;
		const BOOL resource = type >= 58 && type <= 60;
		NSUInteger align = 8, size = resource ? 8 : constant_size(type, &align);
		if (!size)
			return nil;
		align = MAX(align, d.constantBlockAlignment);
		most = MAX(most, align);
		end = (end + align - 1) / align * align;
		for (NSUInteger i = 0; i < MAX(d.arrayLength, 1); i++, end += size) {
			RelishArgument *a = [RelishArgument new];
			a->offset = end;
			a->constant = !resource;
			at[@(d.index + i)] = a;
		}
	}
	return list.count ? [[RelishArgumentEncoder alloc] initWithDevice:self places:at length:(end + most - 1) / most * most alignment:most] : nil;
}

__attribute__((constructor)) static void add_argument_encoders(void)
{
	const struct { const char *cls, *sel; IMP imp; const char *types; } m[] = {
		{"NBTexture", "gpuResourceID", (IMP)texture_id, "{MTLResourceID=Q}16@0:8"},
		{"NBSampler", "gpuResourceID", (IMP)sampler_id, "{MTLResourceID=Q}16@0:8"},
		{"NBFunction", "newArgumentEncoderWithBufferIndex:", (IMP)function_encoder, "@24@0:8Q16"},
		{"NBFunction", "newArgumentEncoderWithBufferIndex:reflection:", (IMP)function_encoder_reflecting, "@32@0:8Q16^@24"},
		{"NBDeviceMethods", "newArgumentEncoderWithArguments:", (IMP)device_encoder, "@24@0:8@16"},
	};
	for (size_t i = 0; i < sizeof m / sizeof *m; i++) {
		Class c = objc_getClass(m[i].cls);
		if (c)
			class_addMethod(c, sel_registerName(m[i].sel), m[i].imp, m[i].types);
	}
	class_addProtocol([RelishArgumentEncoder class], @protocol(MTLArgumentEncoder));
}
#endif
