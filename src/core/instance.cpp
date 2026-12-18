/* Copyright (c) 2020 Adithya Venkatarao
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

#include "instance.h"
#include "physical_device.h"

#include <GLFW/glfw3.h>

#include <array>
#include <iostream>
#include <string>
#include <vector>

#include "common/logger.h"
#include "common/numeric.h"

namespace vulkr
{

namespace
{

struct ValidationLayerFlag
{
	const char *name;
	bool enabled;
};

struct ValidationFeatureFlag
{
	const char *name;
	VkValidationFeatureEnableEXT feature;
	bool enabled;
};

struct DebugUtilsSeverityFlag
{
	const char *name;
	VkDebugUtilsMessageSeverityFlagBitsEXT bit;
	bool enabled;
};

struct DebugUtilsTypeFlag
{
	const char *name;
	VkDebugUtilsMessageTypeFlagsEXT bit;
	bool enabled;
};

// Single source of truth for the validation setup used by Debug builds.
constexpr std::array<ValidationLayerFlag, 2> validationLayerFlags{
	ValidationLayerFlag{ "VK_LAYER_KHRONOS_validation", true },
	ValidationLayerFlag{ "VK_LAYER_KHRONOS_synchronization2", true },
};

constexpr std::array<ValidationFeatureFlag, 5> validationFeatureFlags{
	// GPU - assisted validation is reserved for on - demand bindless / shader debugging.
	ValidationFeatureFlag{ "VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT", VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT, false },
	ValidationFeatureFlag{ "VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_RESERVE_BINDING_SLOT_EXT", VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_RESERVE_BINDING_SLOT_EXT, false },
	ValidationFeatureFlag{ "VK_VALIDATION_FEATURE_ENABLE_BEST_PRACTICES_EXT", VK_VALIDATION_FEATURE_ENABLE_BEST_PRACTICES_EXT, false },
	// Best-practices validation grows without bound and hangs once the shadow passes submit their full caster draw set. 
	ValidationFeatureFlag{ "VK_VALIDATION_FEATURE_ENABLE_DEBUG_PRINTF_EXT", VK_VALIDATION_FEATURE_ENABLE_DEBUG_PRINTF_EXT, true },
	ValidationFeatureFlag{ "VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT", VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT, true },
};

constexpr std::array<DebugUtilsSeverityFlag, 4> debugUtilsSeverityFlags{
	DebugUtilsSeverityFlag{ "VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT", VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT, false },
	DebugUtilsSeverityFlag{ "VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT", VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT, false },
	DebugUtilsSeverityFlag{ "VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT", VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT, true },
	DebugUtilsSeverityFlag{ "VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT", VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT, true },
};

constexpr std::array<DebugUtilsTypeFlag, 3> debugUtilsTypeFlags{
	DebugUtilsTypeFlag{ "VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT", VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT, true },
	DebugUtilsTypeFlag{ "VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT", VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT, true },
	DebugUtilsTypeFlag{ "VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT", VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT, true },
};

template <typename Flags>
std::string joinValidationFlagNames(const Flags &flags, bool enabled)
{
	std::string result;
	for (const auto &flag : flags)
	{
		if (flag.enabled != enabled)
		{
			continue;
		}
		if (!result.empty())
		{
			result += ", ";
		}
		result += flag.name;
	}
	return result.empty() ? "none" : result;
}

std::vector<const char *> enabledValidationLayerNames()
{
	std::vector<const char *> layers;
	for (const ValidationLayerFlag &flag : validationLayerFlags)
	{
		if (flag.enabled)
		{
			layers.push_back(flag.name);
		}
	}
	return layers;
}

} // namespace

Instance::Instance(std::string applicationName)
{
	VK_CHECK(volkInitialize());

#ifdef VULKR_DEBUG
	const std::vector<const char *> validationLayers = enabledValidationLayerNames();
	if (!checkValidationLayerSupport(validationLayers))
	{
		LOGEANDABORT("Validation layers are not available when requested!");
	}
#endif // VULKR_DEBUG

	std::vector<const char *> extensions = getRequiredInstanceExtensions();

	VkApplicationInfo appInfo{
		.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
		.pApplicationName = applicationName.c_str(),
		.applicationVersion = VK_MAKE_VERSION(1, 0, 0),
		.pEngineName = "Vulkr",
		.engineVersion = VK_MAKE_VERSION(1, 0, 0),
		.apiVersion = vulkanApiVersion,
	};

	VkInstanceCreateInfo instanceCreateInfo{
		.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
		.pApplicationInfo = &appInfo,
		.enabledExtensionCount = to_u32_checked(extensions.size()),
		.ppEnabledExtensionNames = extensions.data(),
	};

#ifdef VULKR_DEBUG
	instanceCreateInfo.enabledLayerCount = to_u32(validationLayers.size());
	instanceCreateInfo.ppEnabledLayerNames = validationLayers.data();

	std::vector<VkValidationFeatureEnableEXT> validationFeatureToEnable;
	for (const ValidationFeatureFlag &flag : validationFeatureFlags)
	{
		if (flag.enabled)
		{
			validationFeatureToEnable.push_back(flag.feature);
		}
	}

	VkValidationFeaturesEXT validationFeatures{
		.sType = VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT,
		.enabledValidationFeatureCount = to_u32(validationFeatureToEnable.size()),
		.pEnabledValidationFeatures = validationFeatureToEnable.data(),
	};

	VkDebugUtilsMessageSeverityFlagsEXT messageSeverity{ 0u };
	for (const DebugUtilsSeverityFlag &flag : debugUtilsSeverityFlags)
	{
		if (flag.enabled)
		{
			messageSeverity |= flag.bit;
		}
	}

	VkDebugUtilsMessageTypeFlagsEXT messageType{ 0u };
	for (const DebugUtilsTypeFlag &flag : debugUtilsTypeFlags)
	{
		if (flag.enabled)
		{
			messageType |= flag.bit;
		}
	}

	VkDebugUtilsMessengerCreateInfoEXT debugUtilsCreateInfo{
		.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
		.pNext = &validationFeatures,
		.messageSeverity = messageSeverity,
		.messageType = messageType,
		.pfnUserCallback = debugUtilsMessengerCallback,
	};

	instanceCreateInfo.pNext = &debugUtilsCreateInfo;
#endif // VULKR_DEBUG

	VK_CHECK(vkCreateInstance(&instanceCreateInfo, nullptr, &instance));

	volkLoadInstance(instance);

#ifdef VULKR_DEBUG
	VK_CHECK(vkCreateDebugUtilsMessengerEXT(instance, &debugUtilsCreateInfo, nullptr, &debugUtilsMessenger));
	LOGD("Validation layers enabled: {}", joinValidationFlagNames(validationLayerFlags, true));
	LOGW("Validation layers disabled: {}", joinValidationFlagNames(validationLayerFlags, false));
	LOGD("Validation features enabled: {}", joinValidationFlagNames(validationFeatureFlags, true));
	LOGW("Validation features disabled: {}", joinValidationFlagNames(validationFeatureFlags, false));
	LOGD("Debug utils severities enabled: {}", joinValidationFlagNames(debugUtilsSeverityFlags, true));
	LOGD("Debug utils severities disabled: {}", joinValidationFlagNames(debugUtilsSeverityFlags, false));
	LOGD("Debug utils message types enabled: {}", joinValidationFlagNames(debugUtilsTypeFlags, true));
	LOGD("Debug utils message types disabled: {}", joinValidationFlagNames(debugUtilsTypeFlags, false));
#endif // VULKR_DEBUG
}

Instance::~Instance()
{
#ifdef VULKR_DEBUG
	vkDestroyDebugUtilsMessengerEXT(instance, debugUtilsMessenger, nullptr);
#endif // VULKR_DEBUG
	vkDestroyInstance(instance, nullptr);
}

VkInstance Instance::getHandle() const
{
	return instance;
}

bool Instance::checkValidationLayerSupport(const std::vector<const char *> &layers) const
{
	uint32_t layerCount;
	vkEnumerateInstanceLayerProperties(&layerCount, nullptr);

	std::vector<VkLayerProperties> availableLayers(layerCount);
	vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());

	for (const char *layerName : layers)
	{
		bool layerFound = false;

		for (const auto &layerProperties : availableLayers)
		{
			if (strcmp(layerName, layerProperties.layerName) == 0)
			{
				layerFound = true;
				break;
			}
		}

		if (!layerFound)
		{
			return false;
		}
	}

	return true;
}

std::vector<const char *> Instance::getRequiredInstanceExtensions() const
{
	uint32_t glfwExtensionCount{ 0u };
	const char **glfwExtensions = glfwGetRequiredInstanceExtensions(&glfwExtensionCount);

	std::vector<const char *> extensions(glfwExtensions, glfwExtensions + glfwExtensionCount);

#ifdef VULKR_DEBUG
	extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
#endif // VULKR_DEBUG

	return extensions;
}

VKAPI_ATTR VkBool32 VKAPI_CALL Instance::debugUtilsMessengerCallback(
	VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
	VkDebugUtilsMessageTypeFlagsEXT messageType,
	const VkDebugUtilsMessengerCallbackDataEXT *pCallbackData,
	void *pUserData)
{
	// messageIdName could be null but the messageIdNumber and Message can not
	const char *messageIdName = pCallbackData->pMessageIdName;
	if (pCallbackData->pMessageIdName == nullptr)
	{
		messageIdName = "";
	}

	if (messageSeverity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT)
	{
		// Log messages that are triggered after the cleanup process begin to fail since it seems like the spdlog context cleanup process has already begun
		std::cerr << pCallbackData->messageIdNumber << " - " << messageIdName << ": " << pCallbackData->pMessage << std::endl;
	}
	else if (messageSeverity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT)
	{
		LOGI("{} - {}: {}", pCallbackData->messageIdNumber, messageIdName, pCallbackData->pMessage);
	}
	else if (messageSeverity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
	{
		LOGW("{} - {}: {}", pCallbackData->messageIdNumber, messageIdName, pCallbackData->pMessage);
	}
	else if (messageSeverity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
	{
		LOGE("{} - {}: {}", pCallbackData->messageIdNumber, messageIdName, pCallbackData->pMessage);
	}

	return VK_FALSE;
}

std::unique_ptr<PhysicalDevice> Instance::getSuitablePhysicalDevice()
{
	// Querying valid physical devices on the machine
	uint32_t physicalDeviceCount{ 0u };
	VK_CHECK(vkEnumeratePhysicalDevices(instance, &physicalDeviceCount, nullptr));

	if (physicalDeviceCount < 1)
	{
		LOGEANDABORT("Instance::selectGPU: Couldn't find a physical device that supports Vulkan.");
	}

	std::vector<VkPhysicalDevice> physicalDevices;
	physicalDevices.resize(physicalDeviceCount);
	VK_CHECK(vkEnumeratePhysicalDevices(instance, &physicalDeviceCount, physicalDevices.data()));


	for (const VkPhysicalDevice &physicalDevice : physicalDevices)
	{
		VkPhysicalDeviceProperties properties;
		vkGetPhysicalDeviceProperties(physicalDevice, &properties);

		if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
		{
			return std::make_unique<PhysicalDevice>(*this, physicalDevice);
		}
	}

	// If a discrete GPU isn't found, we default to the first available one
	LOGW("A discrete GPU wasn't found hence the first available one was chosen");
	return std::make_unique<PhysicalDevice>(*this, physicalDevices[0]);
}

} // namespace vulkr