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
#define MAX_SPOT_SHADOW_LIGHTS 16
#define SPOT_SHADOW_FACE_COUNT 6
#define SHADOW_BLOCKER_SAMPLES 12
#define SHADOW_PCF_SAMPLES 16
#define SHADOW_PCSS_SEARCH_RADIUS_TEXELS 12.0
#define SHADOW_PCSS_MIN_RADIUS_TEXELS 2.0
#define SHADOW_DEPTH_EPSILON 1e-5
#define SHADOW_CUBE_MIN_AXIS_DOT 0.25

const float SHADOW_GOLDEN_ANGLE = 2.39996322972865332;
const vec3 INTERLEAVED_GRADIENT_NOISE_MAGIC = vec3(0.06711056, 0.00583715, 52.9829189);

// Matches ShadowData in apps/main/main_app.h (std140).
struct ShadowData
{
	mat4 directionalViewProj[SHADOW_CASCADE_COUNT];
	mat4 pointViewProj[MAX_POINT_SHADOW_LIGHTS * POINT_SHADOW_FACE_COUNT];
	vec4 cascadeSplits; // Far view depth of each cascade
	vec4 cascadeParams; // x depth bias (NDC), y normal bias, z texel size, w directional depth range
	vec4 pointLightPosition[MAX_POINT_SHADOW_LIGHTS]; // xyz position, w emitter radius
	vec4 pointLightParams[MAX_POINT_SHADOW_LIGHTS]; // x near, y far, z world-space depth bias, w texel size
	vec4 shadowFlags; // x = 1 when shadow sampling is enabled
	mat4 spotViewProj[MAX_SPOT_SHADOW_LIGHTS * SPOT_SHADOW_FACE_COUNT];
	vec4 spotParams[MAX_SPOT_SHADOW_LIGHTS]; // x near, y far, z world-space depth bias, w texel size
};

layout(std140, set = 0, binding = 2) uniform ShadowBuffer
{
	ShadowData shadowData;
};

// Comparison samplers used for the final PCF visibility taps.
layout(set = 0, binding = 3) uniform sampler2DArrayShadow csmShadowMaps;
layout(set = 0, binding = 4) uniform sampler2DArrayShadow pointShadowMaps; // per-frame dynamic layer
layout(set = 0, binding = 5) uniform sampler2DArrayShadow staticPointShadowMaps; // cached static layer
layout(set = 0, binding = 6) uniform sampler2DArrayShadow spotShadowMaps; // per-frame dynamic layer
layout(set = 0, binding = 7) uniform sampler2DArrayShadow staticSpotShadowMaps; // cached static layer

// Unfiltered depth samplers used for the PCSS blocker search.
layout(set = 0, binding = 8) uniform sampler2DArray csmDepthMaps;
layout(set = 0, binding = 9) uniform sampler2DArray pointDepthMaps;
layout(set = 0, binding = 10) uniform sampler2DArray staticPointDepthMaps;
layout(set = 0, binding = 11) uniform sampler2DArray spotDepthMaps;
layout(set = 0, binding = 12) uniform sampler2DArray staticSpotDepthMaps;

float interleavedGradientNoise(vec2 pixel)
{
	return fract(INTERLEAVED_GRADIENT_NOISE_MAGIC.z * fract(dot(pixel, INTERLEAVED_GRADIENT_NOISE_MAGIC.xy)));
}

vec2 vogelDiskSample(int index, int count, float rotation)
{
	const float radius = sqrt((float(index) + 0.5) / float(count));
	const float theta = float(index) * SHADOW_GOLDEN_ANGLE + rotation;
	return radius * vec2(cos(theta), sin(theta));
}

// For perspective shadow maps the NDC depth derivative varies with receiver distance. Convert a world-space
// depth bias along the light axis into the normalized [0,1] depth bias at that receiver.
float perspectiveDepthBias(float nearPlane, float farPlane, float receiverDepth, float worldBias)
{
	const float depth = max(receiverDepth, nearPlane);
	return (nearPlane * farPlane * worldBias) / (max(farPlane - nearPlane, SHADOW_DEPTH_EPSILON) * depth * depth);
}

float linearizeShadowDepth(float depth, float nearPlane, float farPlane)
{
	return (nearPlane * farPlane) / max(farPlane - depth * (farPlane - nearPlane), SHADOW_DEPTH_EPSILON);
}

int cubeFaceForDirection(vec3 direction)
{
	const vec3 absDirection = abs(direction);
	if (absDirection.x >= absDirection.y && absDirection.x >= absDirection.z)
	{
		return direction.x > 0.0 ? 0 : 1;
	}
	if (absDirection.y >= absDirection.z)
	{
		return direction.y > 0.0 ? 2 : 3;
	}
	return direction.z > 0.0 ? 4 : 5;
}

vec3 cubeFaceAxis(int face)
{
	if (face == 0) return vec3(1.0, 0.0, 0.0);
	if (face == 1) return vec3(-1.0, 0.0, 0.0);
	if (face == 2) return vec3(0.0, 1.0, 0.0);
	if (face == 3) return vec3(0.0, -1.0, 0.0);
	if (face == 4) return vec3(0.0, 0.0, 1.0);
	return vec3(0.0, 0.0, -1.0);
}

// Receiver-plane slope in a cube face view. Neighboring shadow texels lie on the same surface as the receiver,
// so their depth in light space differs by this slope; subtracting it prevents PCSS from treating the receiver
// itself as a blocker across a wide filter kernel.
float cubeFaceDepthSlope(vec3 normal, int face)
{
	const vec3 axis = cubeFaceAxis(face);
	const float axisComponent = dot(normal, axis);
	const float across = length(normal - axis * axisComponent);
	return across / max(abs(axisComponent), SHADOW_CUBE_MIN_AXIS_DOT);
}

// Returns 1 for fully lit and 0 for fully occluded. Direct light is attenuated by
// SHADOW_OCCLUDED_ATTENUATION when blocked so the forward/deferred paths match the ray-traced path's ambient
// term until IBL exists.
float sampleCascadedShadow(vec3 worldPos, vec3 normal, float viewDepth, float angularRadius)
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
	const float receiverDepth = coord.z - shadowData.cascadeParams.x;
	const float texelSize = shadowData.cascadeParams.z;
	const float rotation = interleavedGradientNoise(gl_FragCoord.xy) * TAU;
	const float searchRadiusUV = SHADOW_PCSS_SEARCH_RADIUS_TEXELS * texelSize;

	// Blocker search against the raw depth layer.
	float blockerDepthSum = 0.0;
	int blockerCount = 0;
	for (int i = 0; i < SHADOW_BLOCKER_SAMPLES; ++i)
	{
		const vec2 offset = vogelDiskSample(i, SHADOW_BLOCKER_SAMPLES, rotation) * searchRadiusUV;
		const float blockerDepth = texture(csmDepthMaps, vec3(uv + offset, float(cascade))).r;
		if (blockerDepth < receiverDepth)
		{
			blockerDepthSum += blockerDepth;
			++blockerCount;
		}
	}
	if (blockerCount == 0)
	{
		return 1.0;
	}

	const float averageBlockerDepth = blockerDepthSum / float(blockerCount);
	const float separationWorld = max(receiverDepth - averageBlockerDepth, 0.0) * shadowData.cascadeParams.w;
	const float penumbraWorld = separationWorld * tan(angularRadius);
	const vec2 cascadeScale = vec2(abs(shadowData.directionalViewProj[cascade][0][0]), abs(shadowData.directionalViewProj[cascade][1][1]));
	const float uvPerWorld = 0.5 * max(cascadeScale.x, cascadeScale.y);
	const float filterRadiusUV = clamp(penumbraWorld * uvPerWorld, SHADOW_PCSS_MIN_RADIUS_TEXELS * texelSize, searchRadiusUV);

	float visibility = 0.0;
	for (int i = 0; i < SHADOW_PCF_SAMPLES; ++i)
	{
		const vec2 offset = vogelDiskSample(i, SHADOW_PCF_SAMPLES, rotation) * filterRadiusUV;
		visibility += texture(csmShadowMaps, vec4(uv + offset, float(cascade), receiverDepth));
	}
	return visibility / float(SHADOW_PCF_SAMPLES);
}

float samplePointShadow(vec3 worldPos, vec3 normal, int shadowSlot, float emitterRadius)
{
	if (shadowSlot < 0 || shadowSlot >= MAX_POINT_SHADOW_LIGHTS)
	{
		return 1.0;
	}

	const vec3 lightPosition = shadowData.pointLightPosition[shadowSlot].xyz;
	const int face = cubeFaceForDirection(worldPos - lightPosition);
	const int faceIndex = shadowSlot * POINT_SHADOW_FACE_COUNT + face;
	const float normalBias = shadowData.cascadeParams.y;
	vec4 clip = shadowData.pointViewProj[faceIndex] * vec4(worldPos + normal * normalBias, 1.0);
	if (clip.w <= 0.0)
	{
		return 1.0;
	}

	const float nearPlane = shadowData.pointLightParams[shadowSlot].x;
	const float farPlane = shadowData.pointLightParams[shadowSlot].y;
	const vec3 coord = clip.xyz / clip.w;
	const vec2 uv = coord.xy * 0.5 + 0.5;
	const float projectionScale = abs(shadowData.pointViewProj[faceIndex][1][1]);
	const float biasScale = perspectiveDepthBias(nearPlane, farPlane, clip.w, 1.0);
	const float centerBias = biasScale * shadowData.pointLightParams[shadowSlot].z;
	const float receiverDepth = coord.z - centerBias;
	if (receiverDepth < 0.0 || receiverDepth > 1.0)
	{
		return 1.0;
	}
	const float slope = cubeFaceDepthSlope(normal, face);
	const float slopeBiasPerUV = biasScale * slope * (2.0 * clip.w / max(projectionScale, SHADOW_DEPTH_EPSILON));
	const float texelSize = shadowData.pointLightParams[shadowSlot].w;
	const float rotation = interleavedGradientNoise(gl_FragCoord.xy) * TAU;
	const float maxRadiusUV = SHADOW_PCSS_SEARCH_RADIUS_TEXELS * texelSize;

	// Blocker search against the raw depth layers.
	float blockerDeltaSum = 0.0;
	int blockerCount = 0;
	for (int i = 0; i < SHADOW_BLOCKER_SAMPLES; ++i)
	{
		const vec2 offset = vogelDiskSample(i, SHADOW_BLOCKER_SAMPLES, rotation) * maxRadiusUV;
		const float sampleDepth = receiverDepth - slopeBiasPerUV * length(offset);
		const vec3 sampleCoord = vec3(uv + offset, float(faceIndex));
		const float dynamicDepth = texture(pointDepthMaps, sampleCoord).r;
		const float staticDepth = texture(staticPointDepthMaps, sampleCoord).r;
		const float blockerDepth = min(dynamicDepth, staticDepth);
		if (blockerDepth < sampleDepth)
		{
			blockerDeltaSum += sampleDepth - blockerDepth;
			++blockerCount;
		}
	}
	if (blockerCount == 0)
	{
		return 1.0;
	}

	const float averageBlockerDepth = clamp(receiverDepth - blockerDeltaSum / float(blockerCount), 0.0, 1.0);
	const float receiverDistance = linearizeShadowDepth(receiverDepth, nearPlane, farPlane);
	const float blockerDistance = linearizeShadowDepth(averageBlockerDepth, nearPlane, farPlane);
	const float penumbraWorld = emitterRadius * max(receiverDistance - blockerDistance, 0.0) / max(blockerDistance, nearPlane);
	const float penumbraUV = penumbraWorld * projectionScale / (2.0 * max(receiverDistance, nearPlane));
	const float filterRadiusUV = clamp(penumbraUV, SHADOW_PCSS_MIN_RADIUS_TEXELS * texelSize, maxRadiusUV);

	float visibility = 0.0;
	for (int i = 0; i < SHADOW_PCF_SAMPLES; ++i)
	{
		const vec2 offset = vogelDiskSample(i, SHADOW_PCF_SAMPLES, rotation) * filterRadiusUV;
		const float sampleDepth = clamp(receiverDepth - slopeBiasPerUV * length(offset), 0.0, 1.0);
		const vec4 coord4 = vec4(uv + offset, float(faceIndex), sampleDepth);
		const float dynamicSample = texture(pointShadowMaps, coord4);
		const float staticSample = texture(staticPointShadowMaps, coord4);
		visibility += min(dynamicSample, staticSample);
	}

	// The dynamic layer contains moving casters and the static layer contains cached casters. A fragment is
	// lit only when neither layer occludes it.
	return visibility / float(SHADOW_PCF_SAMPLES);
}

float sampleSpotShadow(vec3 worldPos, vec3 normal, int shadowSlot, vec3 lightPosition, float emitterRadius)
{
	if (shadowSlot < 0 || shadowSlot >= MAX_SPOT_SHADOW_LIGHTS)
	{
		return 1.0;
	}

	const int face = cubeFaceForDirection(worldPos - lightPosition);
	const int faceIndex = shadowSlot * SPOT_SHADOW_FACE_COUNT + face;
	const float normalBias = shadowData.cascadeParams.y;
	vec4 clip = shadowData.spotViewProj[faceIndex] * vec4(worldPos + normal * normalBias, 1.0);
	if (clip.w <= 0.0)
	{
		return 1.0;
	}

	const float nearPlane = shadowData.spotParams[shadowSlot].x;
	const float farPlane = shadowData.spotParams[shadowSlot].y;
	const vec3 coord = clip.xyz / clip.w;
	const vec2 uv = coord.xy * 0.5 + 0.5;
	const float projectionScale = abs(shadowData.spotViewProj[faceIndex][1][1]);
	const float biasScale = perspectiveDepthBias(nearPlane, farPlane, clip.w, 1.0);
	const float centerBias = biasScale * shadowData.spotParams[shadowSlot].z;
	const float receiverDepth = coord.z - centerBias;
	if (receiverDepth < 0.0 || receiverDepth > 1.0)
	{
		return 1.0;
	}
	const float slope = cubeFaceDepthSlope(normal, face);
	const float slopeBiasPerUV = biasScale * slope * (2.0 * clip.w / max(projectionScale, SHADOW_DEPTH_EPSILON));
	const float texelSize = shadowData.spotParams[shadowSlot].w;
	const float rotation = interleavedGradientNoise(gl_FragCoord.xy) * TAU;
	const float maxRadiusUV = SHADOW_PCSS_SEARCH_RADIUS_TEXELS * texelSize;

	// Blocker search against the raw depth layers.
	float blockerDeltaSum = 0.0;
	int blockerCount = 0;
	for (int i = 0; i < SHADOW_BLOCKER_SAMPLES; ++i)
	{
		const vec2 offset = vogelDiskSample(i, SHADOW_BLOCKER_SAMPLES, rotation) * maxRadiusUV;
		const float sampleDepth = receiverDepth - slopeBiasPerUV * length(offset);
		const vec3 sampleCoord = vec3(uv + offset, float(faceIndex));
		const float dynamicDepth = texture(spotDepthMaps, sampleCoord).r;
		const float staticDepth = texture(staticSpotDepthMaps, sampleCoord).r;
		const float blockerDepth = min(dynamicDepth, staticDepth);
		if (blockerDepth < sampleDepth)
		{
			blockerDeltaSum += sampleDepth - blockerDepth;
			++blockerCount;
		}
	}
	if (blockerCount == 0)
	{
		return 1.0;
	}

	const float averageBlockerDepth = clamp(receiverDepth - blockerDeltaSum / float(blockerCount), 0.0, 1.0);
	const float receiverDistance = linearizeShadowDepth(receiverDepth, nearPlane, farPlane);
	const float blockerDistance = linearizeShadowDepth(averageBlockerDepth, nearPlane, farPlane);
	const float penumbraWorld = emitterRadius * max(receiverDistance - blockerDistance, 0.0) / max(blockerDistance, nearPlane);
	const float penumbraUV = penumbraWorld * projectionScale / (2.0 * max(receiverDistance, nearPlane));
	const float filterRadiusUV = clamp(penumbraUV, SHADOW_PCSS_MIN_RADIUS_TEXELS * texelSize, maxRadiusUV);

	float visibility = 0.0;
	for (int i = 0; i < SHADOW_PCF_SAMPLES; ++i)
	{
		const vec2 offset = vogelDiskSample(i, SHADOW_PCF_SAMPLES, rotation) * filterRadiusUV;
		const float sampleDepth = clamp(receiverDepth - slopeBiasPerUV * length(offset), 0.0, 1.0);
		const vec4 coord4 = vec4(uv + offset, float(faceIndex), sampleDepth);
		const float dynamicSample = texture(spotShadowMaps, coord4);
		const float staticSample = texture(staticSpotShadowMaps, coord4);
		visibility += min(dynamicSample, staticSample);
	}

	return visibility / float(SHADOW_PCF_SAMPLES);
}

float shadowVisibility(const LightData light, vec3 worldPos, vec3 normal, float viewDepth)
{
	if (shadowData.shadowFlags.x != 1.0)
	{
		return 1.0;
	}

	if (light.type == LIGHT_TYPE_POINT)
	{
		return samplePointShadow(worldPos, normal, light.shadowInfo.x, light.lightSize.x);
	}
	if (light.type == LIGHT_TYPE_SPOT)
	{
		return sampleSpotShadow(worldPos, normal, light.shadowInfo.x, light.position, light.lightSize.x);
	}
	return sampleCascadedShadow(worldPos, normal, viewDepth, light.lightSize.y);
}

// Direct-light shadow attenuation. The floor mirrors the ray-traced shadow path's ambient contribution.
float shadowFactor(const LightData light, vec3 worldPos, vec3 normal, float viewDepth)
{
	return mix(SHADOW_OCCLUDED_ATTENUATION, 1.0, shadowVisibility(light, worldPos, normal, viewDepth));
}

#endif // SHADOW_SAMPLING_GLSL
