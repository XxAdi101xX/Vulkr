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

#include "scene_loader.h"

#include "common/logger.h"
#include "common/strings.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <utility>

#include <glm/gtc/quaternion.hpp>
#include <glaze/json.hpp>

namespace vulkr
{

namespace
{

const glz::generic *sceneJsonGet(const glz::generic &object, std::string_view key)
{
	if (!object.holds<glz::generic::object_t>())
	{
		return nullptr;
	}
	const auto &members = object.get<glz::generic::object_t>();
	const auto it = members.find(key);
	return it == members.end() ? nullptr : &it->second;
}

bool sceneJsonGetNumber(const glz::generic &object, std::string_view key, float &out)
{
	const glz::generic *value = sceneJsonGet(object, key);
	if (!value || !value->holds<double>())
	{
		return false;
	}
	out = static_cast<float>(value->get<double>());
	return true;
}

bool sceneJsonGetFloatArray(const glz::generic &object, std::string_view key, float *out, size_t count)
{
	const glz::generic *value = sceneJsonGet(object, key);
	if (!value || !value->holds<glz::generic::array_t>())
	{
		return false;
	}
	const auto &values = value->get<glz::generic::array_t>();
	if (values.size() != count)
	{
		return false;
	}
	for (size_t i = 0u; i < count; ++i)
	{
		if (!values[i].holds<double>())
		{
			return false;
		}
		out[i] = static_cast<float>(values[i].get<double>());
	}
	return true;
}

bool sceneJsonGetVec3(const glz::generic &object, std::string_view key, glm::vec3 &out)
{
	float values[3]{};
	if (!sceneJsonGetFloatArray(object, key, values, 3u))
	{
		return false;
	}
	out = glm::vec3(values[0], values[1], values[2]);
	return true;
}

bool sceneJsonGetQuaternion(const glz::generic &object, std::string_view key, glm::quat &out)
{
	// Scene files store quaternions as [x, y, z, w]
	float values[4]{};
	if (!sceneJsonGetFloatArray(object, key, values, 4u))
	{
		return false;
	}
	out = glm::quat(values[3], values[0], values[1], values[2]);
	return true;
}

std::string sceneJsonGetString(const glz::generic &object, std::string_view key)
{
	const glz::generic *value = sceneJsonGet(object, key);
	if (!value || !value->holds<std::string>())
	{
		return {};
	}
	return value->get<std::string>();
}

void parseSceneDirectionalLight(const glz::generic &node, LightData &light)
{
	light = LightData{};
	light.type = LightType::Directional;
	light.color = glm::vec3(1.0f);
	sceneJsonGetVec3(node, "color", light.color);

	// The file authors directional irradiance, while the engine's directional shader applies
	// directionalIntensityShaderScale, so pre-multiply to keep the effective irradiance equal to the scene
	// file's value.
	float irradiance = 1.0f;
	sceneJsonGetNumber(node, "irradiance", irradiance);
	light.intensity = irradiance / directionalIntensityShaderScale;

	// The scene format orients the light by the direction it travels (-Z in its local space). The engine's
	// directional light stores the direction toward the light as azimuth/elevation angles.
	glm::quat rotation{ 1.0f, 0.0f, 0.0f, 0.0f };
	sceneJsonGetQuaternion(node, "rotation", rotation);
	const glm::vec3 towardLight = glm::normalize(glm::mat3_cast(rotation) * glm::vec3(0.0f, 0.0f, 1.0f));
	float azimuth = std::atan2(towardLight.x, towardLight.z);
	if (azimuth < 0.0f)
	{
		azimuth += tau;
	}
	const float elevation = std::asin(glm::clamp(towardLight.y, -1.0f, 1.0f));
	light.rotation = glm::vec2(glm::degrees(azimuth), glm::degrees(elevation));
	// The angular size drives the PCSS penumbra estimate.
	float angularSize = defaultDirectionalAngularSizeDegrees;
	sceneJsonGetNumber(node, "angularSize", angularSize);
	light.lightSize.y = glm::radians(std::max(angularSize, 0.0f));
}

void parseSceneSpotLight(const glz::generic &node, LightData &light, const std::unordered_map<std::string, uint64_t> &iesProfiles)
{
	light = LightData{};
	light.type = LightType::Spot;
	light.position = glm::vec3(0.0f);
	sceneJsonGetVec3(node, "translation", light.position);
	light.color = glm::vec3(1.0f);
	sceneJsonGetVec3(node, "color", light.color);
	light.intensity = 1.0f;
	sceneJsonGetNumber(node, "intensity", light.intensity);

	// Local -Z is the direction the light travels
	glm::quat rotation{ 1.0f, 0.0f, 0.0f, 0.0f };
	sceneJsonGetQuaternion(node, "rotation", rotation);
	light.direction = glm::normalize(glm::mat3_cast(rotation) * glm::vec3(0.0f, 0.0f, -1.0f));

	float innerAngle = 0.0f;
	float outerAngle = defaultSpotOuterAngleDegrees;
	sceneJsonGetNumber(node, "innerAngle", innerAngle);
	sceneJsonGetNumber(node, "outerAngle", outerAngle);
	outerAngle = glm::clamp(outerAngle, 0.0f, maxSpotOuterAngleDegrees);
	innerAngle = glm::clamp(innerAngle, 0.0f, outerAngle);
	light.coneCos = glm::vec2(std::cos(glm::radians(innerAngle)), std::cos(glm::radians(outerAngle)));

	float range = 0.0f;
	sceneJsonGetNumber(node, "range", range);
	light.range = std::max(range, 0.0f);

	float radius = defaultLightEmitterRadius;
	sceneJsonGetNumber(node, "radius", radius);
	light.lightSize.x = std::max(radius, 0.0f);

	const std::string profile = sceneJsonGetString(node, "profile");
	if (!profile.empty())
	{
		const auto profileIt = iesProfiles.find(toLowerAscii(profile));
		if (profileIt != iesProfiles.end())
		{
			light.iesProfileAddress = profileIt->second;
		}
		else
		{
			LOGW("scene.json references unknown IES profile '{}'", profile);
		}
	}
}

void collectSceneLights(const glz::generic &node, std::vector<NamedLight> &lights, const std::unordered_map<std::string, uint64_t> &iesProfiles)
{
	if (!node.holds<glz::generic::object_t>())
	{
		return;
	}

	// Accept both a scene root with a "graph" array and a bare node with "children"
	if (const glz::generic *graph = sceneJsonGet(node, "graph"); graph && graph->holds<glz::generic::array_t>())
	{
		for (const glz::generic &child : graph->get<glz::generic::array_t>())
		{
			collectSceneLights(child, lights, iesProfiles);
		}
		return;
	}

	const std::string type = sceneJsonGetString(node, "type");
	if (type == "Directional")
	{
		NamedLight namedLight;
		namedLight.name = sceneJsonGetString(node, "name");
		parseSceneDirectionalLight(node, namedLight.light);
		lights.push_back(std::move(namedLight));
	}
	else if (type == "Spot")
	{
		NamedLight namedLight;
		namedLight.name = sceneJsonGetString(node, "name");
		parseSceneSpotLight(node, namedLight.light, iesProfiles);
		lights.push_back(std::move(namedLight));
	}

	if (const glz::generic *children = sceneJsonGet(node, "children"); children && children->holds<glz::generic::array_t>())
	{
		for (const glz::generic &child : children->get<glz::generic::array_t>())
		{
			collectSceneLights(child, lights, iesProfiles);
		}
	}
}

} // namespace

std::vector<NamedLight> loadSceneLighting(const std::string &sceneFilePath, const std::unordered_map<std::string, uint64_t> &iesProfiles)
{
	std::vector<NamedLight> lights;
	std::ifstream file(sceneFilePath, std::ios::binary | std::ios::ate);
	if (!file.is_open())
	{
		return lights;
	}
	const std::streamoff fileSize = file.tellg();
	std::string json;
	if (fileSize > 0)
	{
		json.resize(static_cast<size_t>(fileSize));
		file.seekg(0, std::ios::beg);
		file.read(json.data(), fileSize);
	}
	file.close();

	glz::generic root{};
	const glz::error_ctx error = glz::read_json(root, json);
	if (error)
	{
		LOGE("Failed to parse scene lighting file {} at byte {}; no lights imported", sceneFilePath, error.count);
		return lights;
	}

	collectSceneLights(root, lights, iesProfiles);
	LOGI("Imported {} lights from {}", lights.size(), sceneFilePath);
	return lights;
}

} // namespace vulkr
