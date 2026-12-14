/* Copyright (c) 2026 Adithya Venkatarao
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#ifndef SHADOW_SAMPLING_GLSL
#define SHADOW_SAMPLING_GLSL

#include "gpu_types.glsl"

#define SHADOW_CASCADE_COUNT 4
#define MAX_POINT_SHADOW_LIGHTS 4
#define POINT_SHADOW_FACE_COUNT 6
#define SHADOW_PCF_RADIUS 1

// Matches ShadowData in apps/main/main_app.h (std140).
struct ShadowData
{
	mat4 directionalViewProj[SHADOW_CASCADE_COUNT];
	mat4 pointViewProj[MAX_POINT_SHADOW_LIGHTS * POINT_SHADOW_FACE_COUNT];
	vec4 cascadeSplits; // Far view depth of each cascade
	vec4 cascadeParams; // x depth bias, y normal bias, z texel size, w PCSS light size
	vec4 pointLightPosition[MAX_POINT_SHADOW_LIGHTS]; // xyz position, w PCSS light size
	vec4 pointLightParams[MAX_POINT_SHADOW_LIGHTS]; // x near, y far, z depth bias, w texel size
	vec4 shadowFlags; // x = 1 when shadow sampling is enabled
};

layout(std140, set = 0, binding = 2) uniform ShadowBuffer
{
	ShadowData shadowData;
};

layout(set = 0, binding = 3) uniform sampler2DShadow csmShadowMaps[SHADOW_CASCADE_COUNT];
layout(set = 0, binding = 4) uniform sampler2DShadow pointShadowMaps[MAX_POINT_SHADOW_LIGHTS * POINT_SHADOW_FACE_COUNT]; // per-frame dynamic layer
layout(set = 0, binding = 5) uniform sampler2DShadow staticPointShadowMaps[MAX_POINT_SHADOW_LIGHTS * POINT_SHADOW_FACE_COUNT]; // cached static layer

// Returns 1 for fully lit and 0 for fully occluded. Direct light is attenuated to 0.3 when blocked so the
// forward/deferred paths match the ray-traced path's ambient term until IBL exists.
float sampleCascadedShadow(vec3 worldPos, vec3 normal, float viewDepth)
{
	int cascade = -1;
	for (int i = 0; i < SHADOW_CASCADE_COUNT; ++i)
	{
		if (viewDepth <= shadowData.cascadeSplits[i])
		{
			cascade = i;
			break;
		}
	}
	if (cascade < 0)
	{
		return 1.0;
	}

	// Normal offset removes most acne on curved surfaces; the remaining depth bias is applied to the comparison.
	const float normalBias = shadowData.cascadeParams.y;
	const vec3 biasedWorldPos = worldPos + normal * normalBias;
	vec4 clip = shadowData.directionalViewProj[cascade] * vec4(biasedWorldPos, 1.0);
	if (clip.w <= 0.0)
	{
		return 1.0;
	}

	vec3 coord = clip.xyz / clip.w;
	vec2 uv = coord.xy * 0.5 + 0.5;
	const float depth = coord.z - shadowData.cascadeParams.x;

	vec2 texelSize = vec2(shadowData.cascadeParams.z);
	float visibility = 0.0;
	for (int y = -SHADOW_PCF_RADIUS; y <= SHADOW_PCF_RADIUS; ++y)
	{
		for (int x = -SHADOW_PCF_RADIUS; x <= SHADOW_PCF_RADIUS; ++x)
		{
			visibility += texture(csmShadowMaps[nonuniformEXT(cascade)], vec3(uv + vec2(x, y) * texelSize, depth));
		}
	}

	// PCSS: the blocker search and variable-radius PCF will replace this fixed 3x3 filter. The light size is
	// already uploaded in cascadeParams.w, so no binding or layout change is required for that step.
	return visibility / 9.0;
}

float samplePointShadow(vec3 worldPos, vec3 normal, int shadowSlot)
{
	if (shadowSlot < 0 || shadowSlot >= MAX_POINT_SHADOW_LIGHTS)
	{
		return 1.0;
	}

	const vec3 lightPosition = shadowData.pointLightPosition[shadowSlot].xyz;
	const vec3 toLight = worldPos - lightPosition;
	const vec3 absDirection = abs(toLight);

	int face = 0;
	if (absDirection.x >= absDirection.y && absDirection.x >= absDirection.z)
	{
		face = toLight.x > 0.0 ? 0 : 1;
	}
	else if (absDirection.y >= absDirection.z)
	{
		face = toLight.y > 0.0 ? 2 : 3;
	}
	else
	{
		face = toLight.z > 0.0 ? 4 : 5;
	}

	const int faceIndex = shadowSlot * POINT_SHADOW_FACE_COUNT + face;
	const float normalBias = shadowData.cascadeParams.y;
	vec4 clip = shadowData.pointViewProj[faceIndex] * vec4(worldPos + normal * normalBias, 1.0);
	if (clip.w <= 0.0)
	{
		return 1.0;
	}

	vec3 coord = clip.xyz / clip.w;
	vec2 uv = coord.xy * 0.5 + 0.5;
	const float depth = coord.z - shadowData.pointLightParams[shadowSlot].z;
	const vec2 texelSize = vec2(shadowData.pointLightParams[shadowSlot].w);

	float visibility = 0.0;
	for (int y = -SHADOW_PCF_RADIUS; y <= SHADOW_PCF_RADIUS; ++y)
	{
		for (int x = -SHADOW_PCF_RADIUS; x <= SHADOW_PCF_RADIUS; ++x)
		{
			const vec3 coord3 = vec3(uv + vec2(x, y) * texelSize, depth);
			const float dynamicSample = texture(pointShadowMaps[nonuniformEXT(faceIndex)], coord3);
			const float staticSample = texture(staticPointShadowMaps[nonuniformEXT(faceIndex)], coord3);
			visibility += min(dynamicSample, staticSample);
		}
	}

	// The dynamic layer contains moving casters and the static layer contains cached casters. A fragment is
	// lit only when neither layer occludes it.
	//
	// PCSS: the per-light light size lives in pointLightPosition[shadowSlot].w and the per-face parameters
	// in pointLightParams[shadowSlot]. The blocker search will run in this face's UV space.
	return visibility / 9.0;
}

float shadowVisibility(const LightData light, vec3 worldPos, vec3 normal, float viewDepth)
{
	if (shadowData.shadowFlags.x != 1.0)
	{
		return 1.0;
	}

	if (light.type == 0)
	{
		return samplePointShadow(worldPos, normal, light.shadowInfo.x);
	}
	return sampleCascadedShadow(worldPos, normal, viewDepth);
}

// Direct-light shadow attenuation. The 0.3 floor mirrors the ray-traced shadow path's ambient contribution.
float shadowFactor(const LightData light, vec3 worldPos, vec3 normal, float viewDepth)
{
	return mix(0.3, 1.0, shadowVisibility(light, worldPos, normal, viewDepth));
}

#endif // SHADOW_SAMPLING_GLSL
