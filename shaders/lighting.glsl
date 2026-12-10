#ifndef LIGHTING_GLSL
#define LIGHTING_GLSL

#include "gpu_types.glsl"

vec3 computeLightDirection(const LightData light, vec3 worldPos, out float lightDistance, out float lightIntensity)
{
	lightDistance = 100000.0;
	lightIntensity = light.intensity;

	if (light.type == 0) // Point light
	{
		const vec3 lightDir = light.position - worldPos;
		lightDistance = length(lightDir);
		lightIntensity = light.intensity / (lightDistance * lightDistance);
		return normalize(lightDir);
	}

	// Directional light
	const vec3 lightDir = vec3(
		sin(radians(light.rotation.x)) * cos(radians(light.rotation.y)),
		sin(radians(light.rotation.y)),
		cos(radians(light.rotation.x)) * cos(radians(light.rotation.y))
	);
	lightIntensity *= 0.01;
	return normalize(lightDir);
}


#endif // LIGHTING_GLSL
