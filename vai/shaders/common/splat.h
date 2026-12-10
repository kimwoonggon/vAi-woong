// Shared by the splat kernels. The tile size, the blend limits and the linear
// workgroup index every 1D kernel uses (the host splits a long grid over x and y).
#ifndef SPLAT_COMMON_H
#define SPLAT_COMMON_H

#define SPLAT_TILE 16u
#define SPLAT_ALPHA_MIN (1.0 / 255.0)   // a smaller alpha adds nothing; also the opacity cull
#define SPLAT_ALPHA_MAX 0.99            // alpha clamp
#define SPLAT_T_MIN 1e-4                // a pixel stops once T would fall to this

uint linearGroup()
{
    return gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
}

#endif   // SPLAT_COMMON_H
