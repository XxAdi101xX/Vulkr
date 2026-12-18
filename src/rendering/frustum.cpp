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

#include "frustum.h"

#include <limits>

namespace vulkr
{

namespace
{

glm::vec4 normalizedPlane(const glm::vec4 &plane)
{
	const float length = glm::length(glm::vec3(plane));
	return length > 0.0f ? plane / length : plane;
}

} // namespace

Frustum::Frustum(std::array<glm::vec4, 6> planes) :
	planes{ planes }
{
}

Frustum Frustum::fromViewProjection(const glm::mat4 &viewProj)
{
	const glm::mat4 rows = glm::transpose(viewProj);
	const glm::vec4 row0 = rows[0];
	const glm::vec4 row1 = rows[1];
	const glm::vec4 row2 = rows[2];
	const glm::vec4 row3 = rows[3];

	return Frustum{
		{
			normalizedPlane(row3 + row0), // left
			normalizedPlane(row3 - row0), // right
			normalizedPlane(row3 + row1), // bottom
			normalizedPlane(row3 - row1), // top
			normalizedPlane(row2),        // near (z >= 0)
			normalizedPlane(row3 - row2)  // far (z <= w)
		}
	};
}

bool Frustum::intersectsAABB(const glm::vec3 &localMin, const glm::vec3 &localMax, const glm::mat4 &transform) const
{
	glm::vec3 worldMin(std::numeric_limits<float>::max());
	glm::vec3 worldMax(std::numeric_limits<float>::lowest());
	for (uint32_t corner = 0u; corner < 8u; ++corner)
	{
		const glm::vec3 localCorner{
			(corner & 1u) ? localMax.x : localMin.x,
			(corner & 2u) ? localMax.y : localMin.y,
			(corner & 4u) ? localMax.z : localMin.z
		};
		const glm::vec3 worldCorner = glm::vec3(transform * glm::vec4(localCorner, 1.0f));
		worldMin = glm::min(worldMin, worldCorner);
		worldMax = glm::max(worldMax, worldCorner);
	}

	for (const glm::vec4 &plane : planes)
	{
		const glm::vec3 positiveVertex{
			plane.x >= 0.0f ? worldMax.x : worldMin.x,
			plane.y >= 0.0f ? worldMax.y : worldMin.y,
			plane.z >= 0.0f ? worldMax.z : worldMin.z
		};
		if (glm::dot(glm::vec3(plane), positiveVertex) + plane.w < 0.0f)
		{
			return false;
		}
	}

	return true;
}

} // namespace vulkr
