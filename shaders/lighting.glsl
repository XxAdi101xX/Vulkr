#ifndef LIGHTING_GLSL
#define LIGHTING_GLSL

#include "gpu_types.glsl"

// Must match iesProfileResolutionVertical / iesProfileResolutionHorizontal in apps/main/ies_profile.h
const int IES_PROFILE_VERTICAL_SAMPLES = 128;
const int IES_PROFILE_HORIZONTAL_SAMPLES = 128;

const float NO_LIGHT_DISTANCE = 100000.0;
const float MIN_LIGHT_DISTANCE = 1e-4;
const float SPOT_CONE_COSINE_EPSILON = 1e-4;
const float IES_AXIS_PARALLEL_DOT = 0.999;

layout(buffer_reference, std430) readonly buffer IesProfileLut
{
	float values[];
};

float sampleIesProfile(const IesProfileLut profile, float verticalFraction, float horizontalFraction)
{
	const float verticalCoordinate = clamp(verticalFraction, 0.0, 1.0) * float(IES_PROFILE_VERTICAL_SAMPLES - 1);
	const int v0 = int(verticalCoordinate);
	const int v1 = min(v0 + 1, IES_PROFILE_VERTICAL_SAMPLES - 1);
	const float fv = verticalCoordinate - float(v0);

	// Horizontal rows wrap around the full 360 degree circle
	const float horizontalCoordinate = fract(horizontalFraction) * float(IES_PROFILE_HORIZONTAL_SAMPLES);
	const float hBase = floor(horizontalCoordinate);
	const int h0 = int(hBase) % IES_PROFILE_HORIZONTAL_SAMPLES;
	const int h1 = (h0 + 1) % IES_PROFILE_HORIZONTAL_SAMPLES;
	const float fh = horizontalCoordinate - hBase;

	const float v00 = profile.values[v0 * IES_PROFILE_HORIZONTAL_SAMPLES + h0];
	const float v01 = profile.values[v0 * IES_PROFILE_HORIZONTAL_SAMPLES + h1];
	const float v10 = profile.values[v1 * IES_PROFILE_HORIZONTAL_SAMPLES + h0];
	const float v11 = profile.values[v1 * IES_PROFILE_HORIZONTAL_SAMPLES + h1];
	return mix(mix(v00, v01, fh), mix(v10, v11, fh), fv);
}

vec3 computeLightDirection(const LightData light, vec3 worldPos, out float lightDistance, out float lightIntensity)
{
	lightDistance = NO_LIGHT_DISTANCE;
	lightIntensity = light.intensity;

	if (light.type == LIGHT_TYPE_POINT || light.type == LIGHT_TYPE_SPOT)
	{
		const vec3 toLight = light.position - worldPos;
		const float distance = length(toLight);
		const float clampedDistance = max(distance, MIN_LIGHT_DISTANCE);
		const vec3 L = toLight / clampedDistance;
		lightDistance = distance;
		lightIntensity = light.intensity / (clampedDistance * clampedDistance);

		if (light.type == LIGHT_TYPE_SPOT)
		{
			// -L is the direction from the light to the shaded point
			const vec3 lightToPoint = -L;
			const float cosAngle = dot(lightToPoint, light.direction);
			const float cosOuter = light.coneCos.y;
			const float cosInner = max(light.coneCos.x, cosOuter + SPOT_CONE_COSINE_EPSILON);
			lightIntensity *= smoothstep(cosOuter, cosInner, cosAngle);

			if (light.iesProfileAddress != 0)
			{
				const float verticalAngle = acos(clamp(cosAngle, -1.0, 1.0));
				const vec3 axis = normalize(light.direction);
				// The scene format stores only the beam direction, so use a deterministic tangent frame
				const vec3 reference = abs(axis.y) < IES_AXIS_PARALLEL_DOT ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
				const vec3 tangent = normalize(cross(reference, axis));
				const vec3 bitangent = cross(axis, tangent);
				const float horizontalAngle = atan(dot(lightToPoint, bitangent), dot(lightToPoint, tangent));
				const float verticalFraction = verticalAngle / PI;
				const float horizontalFraction = horizontalAngle / TAU + 0.5;
				lightIntensity *= sampleIesProfile(IesProfileLut(light.iesProfileAddress), verticalFraction, horizontalFraction);
			}

			if (light.range > 0.0)
			{
				// Smooth cutoff at the range so the cone does not end in a hard shell.
				const float t = clamp(distance / light.range, 0.0, 1.0);
				const float window = 1.0 - t * t * t * t;
				lightIntensity *= window * window;
			}
		}

		return L;
	}

	// Directional light
	const vec3 lightDir = vec3(
		sin(radians(light.rotation.x)) * cos(radians(light.rotation.y)),
		sin(radians(light.rotation.y)),
		cos(radians(light.rotation.x)) * cos(radians(light.rotation.y))
	);
	lightIntensity *= DIRECTIONAL_INTENSITY_SCALE;
	return normalize(lightDir);
}


#endif // LIGHTING_GLSL
