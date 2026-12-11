/*
 * The pointer-authentication boundary of librelish_nmb.dylib (relish-metal's Rust in an arm64e process).
 *
 * rustc's arm64e code does not sign or authenticate function pointers: it calls them with a plain blr/br and hands
 * out unsigned ones. The rest of an arm64e platform process (WindowServer, the apps) signs them (IA key, discriminator
 * 0) and authenticates at every indirect call. So, in the dylib only:
 *  - Rust -> C: tools/m5/pac-rewrite.py turns each blr/br Xn in the Rust part of the linked dylib into bl/b
 *    rl_pac_call_xN below, which strips the signature (xpaci; an unsigned pointer passes unchanged) and branches:
 *    TLS thunks, dlsym results, the frontend's callbacks (completion handlers, no-copy deallocators).
 *  - C -> Rust: the imports that take a Rust callback are renamed in the Rust archive (build-m4.sh, llvm-objcopy) to
 *    the rl_pac_* wrappers below, which sign the callback before passing it on.
 * relish-metalbench links the plain archive and needs none of this (its own code is all one kind).
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <pthread.h>
#include <ptrauth.h>
#include <stdint.h>
#include <stdlib.h>
#include <unwind.h>

#define RL_STRIP(f) ptrauth_strip((void *)(f), ptrauth_key_function_pointer)
#define RL_SIGN(f) ptrauth_sign_unauthenticated(RL_STRIP(f), ptrauth_key_function_pointer, 0)

/* Rust -> C: one trampoline a register (x30 is the link register, never a target) */
#define RL_CALL(n)                                                                                                     \
   __attribute__((naked, used, visibility("hidden"))) void rl_pac_call_x##n(void);                                     \
   __attribute__((naked, used, visibility("hidden"))) void rl_pac_call_x##n(void)                                      \
   {                                                                                                                   \
      __asm__ volatile("xpaci x" #n "\n\tbr x" #n);                                                                    \
   }
RL_CALL(0) RL_CALL(1) RL_CALL(2) RL_CALL(3) RL_CALL(4) RL_CALL(5) RL_CALL(6) RL_CALL(7) RL_CALL(8) RL_CALL(9)
RL_CALL(10) RL_CALL(11) RL_CALL(12) RL_CALL(13) RL_CALL(14) RL_CALL(15) RL_CALL(16) RL_CALL(17) RL_CALL(18) RL_CALL(19)
RL_CALL(20) RL_CALL(21) RL_CALL(22) RL_CALL(23) RL_CALL(24) RL_CALL(25) RL_CALL(26) RL_CALL(27) RL_CALL(28) RL_CALL(29)

/* C -> Rust: the callbacks are taken as void * so the compiler neither authenticates nor re-signs what Rust passed */
int rl_pac_pthread_create(pthread_t *thread, const pthread_attr_t *attr, void *start, void *arg);
int
rl_pac_pthread_create(pthread_t *thread, const pthread_attr_t *attr, void *start, void *arg)
{
   return pthread_create(thread, attr, (void *(*)(void *))RL_SIGN(start), arg);
}

extern void _tlv_atexit(void (*destructor)(void *), void *object);
void rl_pac_tlv_atexit(void *destructor, void *object);
void
rl_pac_tlv_atexit(void *destructor, void *object)
{
   _tlv_atexit((void (*)(void *))RL_SIGN(destructor), object);
}

int rl_pac_atexit(void *function);
int
rl_pac_atexit(void *function)
{
   return atexit((void (*)(void))RL_SIGN(function));
}

extern int __cxa_atexit(void (*function)(void *), void *argument, void *shared_object);
int rl_pac_cxa_atexit(void *function, void *argument, void *shared_object);
int
rl_pac_cxa_atexit(void *function, void *argument, void *shared_object)
{
   return __cxa_atexit((void (*)(void *))RL_SIGN(function), argument, shared_object);
}

void rl_pac_dyld_register_func_for_add_image(void *function);
void
rl_pac_dyld_register_func_for_add_image(void *function)
{
   _dyld_register_func_for_add_image((void (*)(const struct mach_header *, intptr_t))RL_SIGN(function));
}

_Unwind_Reason_Code rl_pac_Unwind_Backtrace(void *trace, void *context);
_Unwind_Reason_Code
rl_pac_Unwind_Backtrace(void *trace, void *context)
{
   return _Unwind_Backtrace((_Unwind_Trace_Fn)RL_SIGN(trace), context);
}
