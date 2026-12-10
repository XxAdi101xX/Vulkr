#ifndef NORMAL_MAPPING_GLSL
#define NORMAL_MAPPING_GLSL

// Applies a tangent-space normal sampled from a normal map using the supplied screen-space
// derivatives. The forward and deferred paths obtain those derivatives differently.
vec3 applyTangentSpaceNormal(vec3 tangentNormal, vec3 geometricNormal, vec3 q1, vec3 q2, vec2 st1, vec2 st2)
{
	const vec3 N = normalize(geometricNormal);
	const vec3 T = normalize(q1 * st2.t - q2 * st1.t);
	const vec3 B = -normalize(cross(N, T));
	return normalize(mat3(T, B, N) * tangentNormal);
}


#endif // NORMAL_MAPPING_GLSL
