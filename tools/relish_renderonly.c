/*
 * Darwin: no KMS, so no renderonly scanout. gallium freedreno names these two (freedreno_resource.c); with ro == NULL
 * (the only case here) they are never reached with work to do. Display goes through IOSurfaces later (M5).
 * Copyright 2026 Project Relish. SPDX-License-Identifier: MIT
 */
#include <stddef.h>

#include "renderonly/renderonly.h"

void
renderonly_scanout_destroy(struct renderonly_scanout *scanout, struct renderonly *ro)
{
   (void)scanout;
   (void)ro;
}

struct renderonly_scanout *
renderonly_create_gpu_import_for_resource(struct pipe_resource *rsc, struct renderonly *ro,
                                          struct winsys_handle *out_handle)
{
   (void)rsc;
   (void)ro;
   (void)out_handle;
   return NULL;
}

struct renderonly_scanout *
renderonly_create_kms_dumb_buffer_for_resource(struct pipe_resource *rsc, struct renderonly *ro,
                                               struct winsys_handle *out_handle)
{
   (void)rsc;
   (void)ro;
   (void)out_handle;
   return NULL;
}
