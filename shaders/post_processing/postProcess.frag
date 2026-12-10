#version 460

// Temporal anti-aliasing resolve and display transform.
//
// The scene color is HDR (RGBA16F). This pass applies the shared exposure and tone mapping,
// resolves the history, and encodes the LDR result for the UNORM swapchain target. The history
// image stores display-encoded color; it is decoded before blending and re-encoded on output.

layout(set = 0, binding = 0) uniform sampler2D historyImage;
layout(set = 0, binding = 1) uniform sampler2D velocityImage;
layout(set = 0, binding = 2) uniform sampler2D sceneColorImage;

layout(push_constant) uniform PostProcessPushConstant
{
	vec2 imageExtent;     // Render target size in pixels
	vec2 currentJitter;   // This frame's sub-pixel jitter in pixels (x right, y down)
	vec2 previousJitter;  // Jitter that was used to render the history image, in pixels (x right, y down)
	float historyWeight;  // Weight of the history sample; 0 disables temporal accumulation
	float brightness;     // Pre-tone-mapping exposure
} pushConstant;

layout(location = 0) out vec4 outColor;

vec3 Uncharted2Tonemap(vec3 x)
{
	const float A = 0.15;
	const float B = 0.50;
	const float C = 0.10;
	const float D = 0.20;
	const float E = 0.02;
	const float F = 0.30;
	return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F;
}

// Exposure + filmic tone mapping. The result is linear display-referred color in [0, 1].
vec3 toDisplayLinear(vec3 hdrColor)
{
	const float whitePoint = 11.2;
	const vec3 exposed = hdrColor * pushConstant.brightness;
	return clamp(Uncharted2Tonemap(exposed) / Uncharted2Tonemap(vec3(whitePoint)), 0.0, 1.0);
}

vec3 linearToSRGB(vec3 color)
{
	color = clamp(color, 0.0, 1.0);
	const vec3 low = color * 12.92;
	const vec3 high = 1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055;
	return mix(low, high, step(vec3(0.0031308), color));
}

vec3 sRGBToLinear(vec3 color)
{
	color = clamp(color, 0.0, 1.0);
	const vec3 low = color / 12.92;
	const vec3 high = pow((color + 0.055) / 1.055, vec3(2.4));
	return mix(low, high, step(vec3(0.04045), color));
}

void main()
{
	ivec2 pixel = ivec2(gl_FragCoord.xy);
	ivec2 maxPixel = ivec2(pushConstant.imageExtent) - 1;

	vec3 currentColor = toDisplayLinear(texelFetch(sceneColorImage, clamp(pixel, ivec2(0), maxPixel), 0).rgb);

	// Clamp the history against the current frame's 3x3 neighborhood so stale colors from disocclusions and
	// moving geometry cannot bleed into the resolved image. The comparison happens in linear display space.
	vec3 minColor = currentColor;
	vec3 maxColor = currentColor;
	for (int y = -1; y <= 1; ++y)
	{
		for (int x = -1; x <= 1; ++x)
		{
			ivec2 sampleCoord = clamp(pixel + ivec2(x, y), ivec2(0), maxPixel);
			vec3 sampleColor = toDisplayLinear(texelFetch(sceneColorImage, sampleCoord, 0).rgb);
			minColor = min(minColor, sampleColor);
			maxColor = max(maxColor, sampleColor);
		}
	}

	vec3 resolvedColor = currentColor;
	if (pushConstant.historyWeight > 0.0)
	{
		// Velocity is stored in normalized screen space with the y axis pointing down, so scaling it by the
		// render target size gives the surface motion in pixels. Subtracting it from the current pixel walks
		// back to where this surface point was in the previous frame; the jitter delta accounts for the
		// history image having been rendered with a different sub-pixel offset.
		vec2 velocity = texelFetch(velocityImage, clamp(pixel, ivec2(0), maxPixel), 0).xy * pushConstant.imageExtent;
		if (!(dot(velocity, velocity) < 1.0e12)) // Guard against unpopulated velocity targets
		{
			velocity = vec2(0.0);
		}

		vec2 previousPixel = gl_FragCoord.xy - velocity + (pushConstant.previousJitter - pushConstant.currentJitter);
		previousPixel = clamp(previousPixel, vec2(0.5), vec2(pushConstant.imageExtent) - 0.5);
		vec2 historyUv = previousPixel / pushConstant.imageExtent;

		// The history target is display-encoded; decode it before clamping and blending in linear display space
		vec3 historyColor = sRGBToLinear(texture(historyImage, historyUv).rgb);
		historyColor = clamp(historyColor, minColor, maxColor);
		resolvedColor = mix(currentColor, historyColor, pushConstant.historyWeight);
	}

	outColor = vec4(linearToSRGB(resolvedColor), 1.0);
}
