// Shared color-space and tone-mapping helpers.

#ifndef COLOR_GLSL
#define COLOR_GLSL

vec3 sRGBToLinear(vec3 color)
{
	color = clamp(color, 0.0, 1.0);
	const vec3 low = color / 12.92;
	const vec3 high = pow((color + 0.055) / 1.055, vec3(2.4));
	return mix(low, high, step(vec3(0.04045), color));
}

vec3 linearToSRGB(vec3 color)
{
	color = clamp(color, 0.0, 1.0);
	const vec3 low = color * 12.92;
	const vec3 high = 1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055;
	return mix(low, high, step(vec3(0.0031308), color));
}

// Decodes an sRGB-encoded RGBA color; alpha is left untouched
vec4 SRGBtoLINEAR(vec4 srgbIn)
{
	return vec4(sRGBToLinear(srgbIn.rgb), srgbIn.a);
}

// Filmic tone-mapping curve from Uncharted 2; normalize with a white point before use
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

#endif // COLOR_GLSL
