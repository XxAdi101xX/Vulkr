/* Copyright (c) 2023 Adithya Venkatarao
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

#include "main_app.h"
#include "platform/platform.h"

#include <cmath>
#include <thread>

 // TODO move this into raytracing helpers file when it's created
VkTransformMatrixKHR toTransformMatrixKHR(glm::mat4 matrix)
{
	glm::mat4 temp = glm::transpose(matrix);
	VkTransformMatrixKHR outMatrix;
	memcpy(&outMatrix, &temp, sizeof(VkTransformMatrixKHR));
	return outMatrix;
}

namespace vulkr
{

MainApp::MainApp(Platform &platform, std::string name) : Application{ platform, name } {}

MainApp::~MainApp()
{
	device->waitIdle();

	semaphorePool.reset();
	fencePool.reset();

	cleanupSwapchain();

	textureSampler.reset();
	gBufferSampler.reset();
	taaSampler.reset();

	globalDescriptorSetLayout.reset();
	objectDescriptorSetLayout.reset();
	textureDescriptorSetLayout.reset();
	postProcessingDescriptorSetLayout.reset();
	taaDescriptorSetLayout.reset();
	particleComputeDescriptorSetLayout.reset();
	gltfMaterialSamplersDescriptorSetLayout.reset();
	allGltfMaterialSamplersDescriptorSetLayout.reset();
	gltfNodeDescriptorSetLayout.reset();
	gltfMaterialDescriptorSetLayout.reset();
	geometryBufferDescriptorSetLayout.reset();

	for (auto &it : objModelRenderingDataList)
	{
		it.indexBuffer.reset();
		it.vertexBuffer.reset();
		it.materialsBuffer.reset();
		it.materialsIndexBuffer.reset();
	}
	objModelRenderingDataList.clear();
	objInstances.clear();
	gltfInstances.clear();

	for (auto &it : gltfModelRenderingDataList)
	{
		it.gltfModel.destroy(device.get());
		it.materialsBuffer.reset();
	}
	gltfModelRenderingDataList.clear();

	for (auto &it : textureImageViews)
	{
		it.reset();
	}

	m_gltfDynamicMeshes.clear();
	m_gltfDynamicScratchBuffer.reset();
	m_blas.clear();
	m_tlas.reset();
	m_instBuffer.reset();
	m_rtInstanceBuffer.reset();
	m_gltfPrimitiveBuffer.reset();
	m_rtSBTBuffer.reset();

	for (uint32_t i = 0; i < maxFramesInFlight; ++i)
	{
		frameData.commandPools[i].reset();
	}

	ImGui_ImplVulkan_Shutdown();
	ImGui_ImplGlfw_Shutdown();
	ImGui::DestroyContext();

	imguiPool.reset();

	device.reset();

	if (m_surface != VK_NULL_HANDLE)
	{
		vkDestroySurfaceKHR(m_instance->getHandle(), m_surface, nullptr);
	}

	m_instance.reset();
}

void MainApp::cleanupSwapchain()
{
	// Command buffers
	for (uint32_t i = 0u; i < maxFramesInFlight; ++i)
	{
		for (uint32_t j = 0u; j < commandBufferCountForFrame; ++j)
		{
			frameData.commandBuffers[i][j].reset();
		}
	}

	// Depth image
	depthImageView.reset();

	// Framebuffers
	for (uint32_t i = 0u; i < maxFramesInFlight; ++i)
	{
		frameData.offscreenFramebuffers[i].reset();
		frameData.postProcessFramebuffers[i].reset();
		frameData.geometryBufferFramebuffers[i].reset();
		frameData.deferredShadingFramebuffers[i].reset();
	}

	// Pipelines
	pipelines.pbr.pipeline.reset();
	pipelines.pbr.pipelineState.reset();
	pipelines.pbrDoubleSided.pipeline.reset();
	pipelines.pbrDoubleSided.pipelineState.reset();
	pipelines.offscreen.pipeline.reset();
	pipelines.offscreen.pipelineState.reset();
	pipelines.postProcess.pipeline.reset();
	pipelines.postProcess.pipelineState.reset();
	pipelines.computeModelAnimation.pipeline.reset();
	pipelines.computeModelAnimation.pipelineState.reset();
	pipelines.computeParticleCalculate.pipeline.reset();
	pipelines.computeParticleCalculate.pipelineState.reset();
	pipelines.computeParticleIntegrate.pipeline.reset();
	pipelines.computeParticleIntegrate.pipelineState.reset();
	pipelines.rayTracing.pipeline.reset();
	pipelines.rayTracing.pipelineState.reset();
	pipelines.mrtGeometryBuffer.pipeline.reset();
	pipelines.mrtGeometryBuffer.pipelineState.reset();
	pipelines.mrtGeometryBufferObj.pipeline.reset();
	pipelines.mrtGeometryBufferObj.pipelineState.reset();
	pipelines.mrtGeometryBufferDoubleSided.pipeline.reset();
	pipelines.mrtGeometryBufferDoubleSided.pipelineState.reset();
	pipelines.mrtGeometryBufferAlphaTest.pipeline.reset();
	pipelines.mrtGeometryBufferAlphaTest.pipelineState.reset();
	pipelines.mrtGeometryBufferAlphaTestDoubleSided.pipeline.reset();
	pipelines.mrtGeometryBufferAlphaTestDoubleSided.pipelineState.reset();
	pipelines.deferredShading.pipeline.reset();
	pipelines.deferredShading.pipelineState.reset();

	// Renderpasses
	mainRenderPass.renderPass.reset();
	mainRenderPass.subpasses.clear();
	mainRenderPass.inputAttachments.clear();
	mainRenderPass.colorAttachments.clear();
	mainRenderPass.resolveAttachments.clear();
	mainRenderPass.depthStencilAttachments.clear();
	mainRenderPass.preserveAttachments.clear();

	mrtGeometryBufferRenderPass.renderPass.reset();
	mrtGeometryBufferRenderPass.subpasses.clear();
	mrtGeometryBufferRenderPass.inputAttachments.clear();
	mrtGeometryBufferRenderPass.colorAttachments.clear();
	mrtGeometryBufferRenderPass.resolveAttachments.clear();
	mrtGeometryBufferRenderPass.depthStencilAttachments.clear();
	mrtGeometryBufferRenderPass.preserveAttachments.clear();

	deferredShadingRenderPass.renderPass.reset();
	deferredShadingRenderPass.subpasses.clear();
	deferredShadingRenderPass.inputAttachments.clear();
	deferredShadingRenderPass.colorAttachments.clear();
	deferredShadingRenderPass.resolveAttachments.clear();
	deferredShadingRenderPass.depthStencilAttachments.clear();
	deferredShadingRenderPass.preserveAttachments.clear();

	postRenderPass.renderPass.reset();
	postRenderPass.subpasses.clear();
	postRenderPass.inputAttachments.clear();
	postRenderPass.colorAttachments.clear();
	postRenderPass.resolveAttachments.clear();
	postRenderPass.depthStencilAttachments.clear();
	postRenderPass.preserveAttachments.clear();

	postProcessUiRenderPass.renderPass.reset();
	postProcessUiRenderPass.subpasses.clear();
	postProcessUiRenderPass.inputAttachments.clear();
	postProcessUiRenderPass.colorAttachments.clear();
	postProcessUiRenderPass.resolveAttachments.clear();
	postProcessUiRenderPass.depthStencilAttachments.clear();
	postProcessUiRenderPass.preserveAttachments.clear();

	// Swapchain
	swapchain.reset();

	// Buffers
	lightBuffer.reset();
	cameraBuffer.reset();
	previousFrameCameraBuffer.reset();
	gltfInstanceBuffer.reset();
	objInstanceBuffer.reset();
	previousFrameObjInstanceBuffer.reset();
	particleBuffer.reset();
	gltfMaterialsBuffer.reset();

	// Descriptor Sets
	globalDescriptorSet.reset();
	objectDescriptorSet.reset();
	postProcessingDescriptorSet.reset();
	taaDescriptorSet.reset();
	particleComputeDescriptorSet.reset();
	// textureDescriptorSet.reset(); // Don't need to reset textureDescriptorSet this one up on recreate since the texture data is the same across different swapchain configurations
	raytracingDescriptorSet.reset();
	geometryBufferDescriptorSet.reset();
	allGltfMaterialSamplersDescriptorSet.reset();
	gltfMaterialDescriptorSet.reset();

	// Textures
	outputImageView.reset();
	postProcessImageView.reset();
	historyImageView.reset();
	velocityImageView.reset();
	positionImageView.reset();
	normalImageView.reset();
	uv0ImageView.reset();
	uv1ImageView.reset();
	color0ImageView.reset();
	materialIndexImageView.reset();

	for (uint8_t i = 0; i < std::thread::hardware_concurrency(); ++i)
	{
		initCommandPools[i].reset();
	}

	descriptorPool.reset();

	m_rtDescSetLayout.reset();
	m_rtDescPool.reset();

	cameraController.reset();
}

void MainApp::prepare()
{
	Application::prepare();

	// Default to forward rendering
	activeRenderingTechnique = RenderingTechnique::FORWARD;

	setupTimer();
	initializeHaltonSequenceArray();

	createInstance();
	createSurface();
	createDevice();

	// For simplicity, we will try to get a queue that supports graphics, compute, transfer and present
	int32_t desiredQueueFamilyIndex = device->getQueueFamilyIndexByFlags(VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT, true);

	// TODO: check if ray tracing requires a compute queue, currently it is just using the graphics queue and not checking for compute capabilities
	if (desiredQueueFamilyIndex >= 0)
	{
		m_graphicsQueue = device->getQueue(to_u32(desiredQueueFamilyIndex), 0u);
		m_computeQueue = device->getQueue(to_u32(desiredQueueFamilyIndex), 0u);
		m_presentQueue = device->getQueue(to_u32(desiredQueueFamilyIndex), 0u);
		m_transferQueue = device->getQueue(to_u32(desiredQueueFamilyIndex), 0u);
	}
	else
	{
		// TODO: add concurrency with separate transfer queues
		LOGEANDABORT("TODO: Devices where a queue supporting graphics, compute and transfer do not exist are not supported yet");

		// Find a queue that supports graphics and present operations
		int32_t desiredGraphicsQueueFamilyIndex = device->getQueueFamilyIndexByFlags(VK_QUEUE_GRAPHICS_BIT, true);
		if (desiredGraphicsQueueFamilyIndex >= 0)
		{
			m_graphicsQueue = device->getQueue(to_u32(desiredGraphicsQueueFamilyIndex), 0u);
			m_presentQueue = device->getQueue(to_u32(desiredGraphicsQueueFamilyIndex), 0u);
		}
		else
		{
			int32_t graphicsQueueFamilyIndex = device->getQueueFamilyIndexByFlags(VK_QUEUE_GRAPHICS_BIT, false);
			int32_t presentQueueFamilyIndex = device->getQueueFamilyIndexByFlags(0u, true);

			if (graphicsQueueFamilyIndex < 0 || presentQueueFamilyIndex < 0)
			{
				LOGEANDABORT("Unable to find a queue that supports graphics and/or presentation")
			}
			m_graphicsQueue = device->getQueue(to_u32(graphicsQueueFamilyIndex), 0u);
			m_presentQueue = device->getQueue(to_u32(presentQueueFamilyIndex), 0u);
		}

		// Find a queue that supports transfer operations
		int32_t desiredTransferQueueFamilyIndex = device->getQueueFamilyIndexByFlags(VK_QUEUE_TRANSFER_BIT, false);
		if (desiredTransferQueueFamilyIndex < 0)
		{
			LOGEANDABORT("Unable to find a queue that supports transfer operations");
			m_transferQueue = device->getQueue(to_u32(desiredTransferQueueFamilyIndex), 0u);
		}
	}

	createSwapchain();
	createCommandPools();
	createCommandBuffers();
	createImageResourcesForFrames();
	createDepthResources();
	createMainRenderPass();
	createPostRenderPass();
	createPostProcessUiRenderPass();
	createMrtGeometryBufferRenderPass();
	createDeferredShadingRenderPass();
	createFramebuffers();

	initializeImGui();
	loadModels();

	createDescriptorSetLayouts();
	createMainRasterizationPipeline();
	//createModelAnimationComputePipeline();
	createPostProcessingPipeline();
	createPbrRasterizationPipeline();
	createMrtGeometryBufferPipeline();
	createDeferredShadingPipeline();
	createTextureSampler();
	createGBufferSampler();
	createTaaSampler();
	createUniformBuffers();
	createSSBOs();
	prepareParticleData();
	createParticleCalculateComputePipeline();
	createParticleIntegrateComputePipeline();
	createDescriptorPool();
	createDescriptorSets();
	setupCamera();
	createSceneInstances();
	createSceneLights();

	buildBlas();
	buildTlas(false);
	createRaytracingInstanceBuffers();
	createRaytracingDescriptorPool();
	createRaytracingDescriptorLayout();
	createRaytracingDescriptorSets();
	createRaytracingPipeline();
	createRaytracingShaderBindingTable();

	createSemaphoreAndFencePools();
	setupSynchronizationObjects();

	initializeBufferData();

	// Ensure that the first tick is with respect to the time after all of the steup
	drawingTimer->tick();
}

void MainApp::update()
{
	cameraController->update(getDeltaTime());

	fencePool->wait(&frameData.inFlightFences[currentFrame]);
	fencePool->reset(&frameData.inFlightFences[currentFrame]);

	// Now that we are sure that the commands finished executing, we can safely reset the command buffers for the frame to begin recording again
	for (uint32_t i = 0u; i < commandBufferCountForFrame; ++i)
	{
		frameData.commandBuffers[currentFrame][i]->reset();
	}

	uint32_t swapchainImageIndex;
	VkResult result = vkAcquireNextImageKHR(device->getHandle(), swapchain->getHandle(), std::numeric_limits<uint64_t>::max(), frameData.imageAvailableSemaphores[currentFrame], VK_NULL_HANDLE, &swapchainImageIndex);
	if (result == VK_ERROR_OUT_OF_DATE_KHR)
	{
		recreateSwapchain();
		return;
	}
	else if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR)
	{
		LOGEANDABORT("Failed to acquire swap chain image");
	}

	if (imagesInFlight[swapchainImageIndex] != VK_NULL_HANDLE)
	{
		// TODO: enabling this check causes errors on swapchain recreation, will need to eventually resolve this for correctness
		fencePool->wait(&imagesInFlight[swapchainImageIndex]);
	}
	imagesInFlight[swapchainImageIndex] = frameData.inFlightFences[currentFrame];

	// Maintain the deltaTime for both frames in flight
	if (currentFrame == 0)
	{
		computeParticlesPushConstants.deltaTime = static_cast<float>(drawingTimer->tick());
	}
	drawImGuiInterface();
	animateWusonInstances();
	updateGltfAnimations(getDeltaTime());
	dataUpdatePerFrame();

	if (activeRenderingTechnique == RenderingTechnique::RAY_TRACING)
	{
		buildTlas(true);
	}

	const bool taaActive = temporalAntiAliasingEnabled && activeRenderingTechnique == RenderingTechnique::FORWARD;
	glm::vec2 jitterPixels{ 0.0f }; // Screen space jitter in pixels, x right and y up
	if (taaActive)
	{
		// The history is invalid on the frame the view changed, so jittering it would only add sub-pixel wobble
		// without any temporal samples to average. Subsequent frames cycle through the Halton sequence and
		// accumulate, which is what turns the jitter into anti-aliasing.
		const int historyFrames = std::max(taaPushConstants.frameSinceViewChange, 0);
		if (historyFrames > 0)
		{
			jitterPixels = haltonSequence[historyFrames % static_cast<int>(taaDepth)];
			const float extentX = static_cast<float>(swapchain->getProperties().imageExtent.width);
			const float extentY = static_cast<float>(swapchain->getProperties().imageExtent.height);
			// One pixel spans 2 units in normalized device coordinates
			taaPushConstants.jitter = glm::vec2(jitterPixels.x * 2.0f / extentX, jitterPixels.y * 2.0f / extentY);
		}
		else
		{
			taaPushConstants.jitter = glm::vec2(0.0f);
		}

		// Ramp the current frame's contribution down as the history accumulates, but never below 1/(taaMaxHistoryFrames+1)
		const int accumulatedFrames = std::min(historyFrames, static_cast<int>(taaMaxHistoryFrames));
		postProcessPushConstants.historyWeight = 1.0f - 1.0f / static_cast<float>(accumulatedFrames + 1);
	}
	else
	{
		taaPushConstants.jitter = glm::vec2(0.0f);
		postProcessPushConstants.historyWeight = 0.0f;
	}
	// The shader works in framebuffer space, where y grows downwards
	postProcessPushConstants.currentJitter = glm::vec2(jitterPixels.x, -jitterPixels.y);
	postProcessPushConstants.previousJitter = previousTaaJitter;

	// Begin command buffer for offscreen pass
	frameData.commandBuffers[currentFrame][0]->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);

	// The depth image is shared by both frames in flight and every render pass clears it, so discard its previous contents
	// and order the layout transition after all of the work submitted before this frame, including the previous frame's depth store
	VkImageAspectFlags depthAspectMask = isDepthStencilFormat(depthImageView->getFormat())
		? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT
		: VK_IMAGE_ASPECT_DEPTH_BIT;

	VkImageMemoryBarrier2 transitionDepthLayoutBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	transitionDepthLayoutBarrier.pNext = nullptr;
	transitionDepthLayoutBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	transitionDepthLayoutBarrier.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	transitionDepthLayoutBarrier.dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
	transitionDepthLayoutBarrier.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	transitionDepthLayoutBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	transitionDepthLayoutBarrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	transitionDepthLayoutBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionDepthLayoutBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionDepthLayoutBarrier.image = depthImageView->getImage()->getHandle();
	transitionDepthLayoutBarrier.subresourceRange = { depthAspectMask, 0u, 1u, 0u, 1u };

	VkDependencyInfo depthDependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	depthDependencyInfo.pNext = nullptr;
	depthDependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
	depthDependencyInfo.memoryBarrierCount = 0u;
	depthDependencyInfo.pMemoryBarriers = nullptr;
	depthDependencyInfo.bufferMemoryBarrierCount = 0u;
	depthDependencyInfo.pBufferMemoryBarriers = nullptr;
	depthDependencyInfo.imageMemoryBarrierCount = 1u;
	depthDependencyInfo.pImageMemoryBarriers = &transitionDepthLayoutBarrier;

	vkCmdPipelineBarrier2KHR(frameData.commandBuffers[currentFrame][0]->getHandle(), &depthDependencyInfo);

	// Invoke compute shader to compute particle positions and velocity
	computeParticles();

	// Compute vertices with compute shader; need to uncomment createModelAnimationComputePipeline if using this TODO: fix the validation errors that happen when this is enabled, might be due to incorrect sytnax with obj buffer in animate.comp or the fact that the objBuffer is readonly? Not totally sure.
	//animateWithCompute(); 

	if (activeRenderingTechnique == RenderingTechnique::RAY_TRACING)
	{
		// Add memory barrier to ensure that the particleIntegrate computer shader has finished writing to the currentFrameObjInstanceBuffer
		VkMemoryBarrier2 memoryBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
		memoryBarrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
		memoryBarrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
		memoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		memoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;

		VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dependencyInfo.pNext = nullptr;
		dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
		dependencyInfo.memoryBarrierCount = 1u;
		dependencyInfo.pMemoryBarriers = &memoryBarrier;
		dependencyInfo.bufferMemoryBarrierCount = 0u;
		dependencyInfo.pBufferMemoryBarriers = nullptr;
		dependencyInfo.imageMemoryBarrierCount = 0u;
		dependencyInfo.pImageMemoryBarriers = nullptr;

		vkCmdPipelineBarrier2KHR(frameData.commandBuffers[currentFrame][0]->getHandle(), &dependencyInfo);

		raytrace();
	}
	else if (activeRenderingTechnique == RenderingTechnique::FORWARD)
	{
		// Add memory barrier to ensure that the particleIntegrate computer shader has finished writing to the currentFrameObjInstanceBuffer
		VkMemoryBarrier2 memoryBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
		memoryBarrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
		memoryBarrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
		memoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		memoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;

		VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dependencyInfo.pNext = nullptr;
		dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
		dependencyInfo.memoryBarrierCount = 1u;
		dependencyInfo.pMemoryBarriers = &memoryBarrier;
		dependencyInfo.bufferMemoryBarrierCount = 0u;
		dependencyInfo.pBufferMemoryBarriers = nullptr;
		dependencyInfo.imageMemoryBarrierCount = 0u;
		dependencyInfo.pImageMemoryBarriers = nullptr;

		vkCmdPipelineBarrier2KHR(frameData.commandBuffers[currentFrame][0]->getHandle(), &dependencyInfo);

		frameData.commandBuffers[currentFrame][0]->beginRenderPass(*mainRenderPass.renderPass, *(frameData.offscreenFramebuffers[currentFrame]), swapchain->getProperties().imageExtent, offscreenFramebufferClearValues, VK_SUBPASS_CONTENTS_INLINE);
		rasterizeObj();
		rasterizeGltf();
		frameData.commandBuffers[currentFrame][0]->endRenderPass();
	}
	else if (activeRenderingTechnique == RenderingTechnique::DEFERRED)
	{
		// Add memory barrier to ensure that the particleIntegrate computer shader has finished writing to the currentFrameObjInstanceBuffer
		VkMemoryBarrier2 memoryBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
		memoryBarrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
		memoryBarrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
		memoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		memoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;

		VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dependencyInfo.pNext = nullptr;
		dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
		dependencyInfo.memoryBarrierCount = 1u;
		dependencyInfo.pMemoryBarriers = &memoryBarrier;
		dependencyInfo.bufferMemoryBarrierCount = 0u;
		dependencyInfo.pBufferMemoryBarriers = nullptr;
		dependencyInfo.imageMemoryBarrierCount = 0u;
		dependencyInfo.pImageMemoryBarriers = nullptr;

		vkCmdPipelineBarrier2KHR(frameData.commandBuffers[currentFrame][0]->getHandle(), &dependencyInfo);

		frameData.commandBuffers[currentFrame][0]->beginRenderPass(*mrtGeometryBufferRenderPass.renderPass, *(frameData.geometryBufferFramebuffers[currentFrame]), swapchain->getProperties().imageExtent, geometryBufferFramebufferClearValues, VK_SUBPASS_CONTENTS_INLINE);
		rasterizeObjDeferred();
		rasterizeGltf();
		frameData.commandBuffers[currentFrame][0]->endRenderPass();
	}

	// End command buffer for offscreen pass
	frameData.commandBuffers[currentFrame][0]->end();

	// I have setup a subpass dependency to ensure that the render pass waits for the swapchain to finish reading from the image before accessing it
	// hence I don't need to set the wait stages to VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT 
	VkCommandBufferSubmitInfo offscreenCommandBufferSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	offscreenCommandBufferSubmitInfo.pNext = nullptr;
	offscreenCommandBufferSubmitInfo.commandBuffer = frameData.commandBuffers[currentFrame][0]->getHandle();
	offscreenCommandBufferSubmitInfo.deviceMask = 0u;

	VkSemaphoreSubmitInfo offScreenWaitSemaphoreSubmitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	offScreenWaitSemaphoreSubmitInfo.pNext = nullptr;
	offScreenWaitSemaphoreSubmitInfo.semaphore = frameData.imageAvailableSemaphores[currentFrame];
	offScreenWaitSemaphoreSubmitInfo.value = 0u; // Optional: ignored since this isn't a timeline semaphore
	offScreenWaitSemaphoreSubmitInfo.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	offScreenWaitSemaphoreSubmitInfo.deviceIndex = 0u; // replaces VkDeviceGroupSubmitInfo but we don't have that in our pNext chain so not used.

	VkSemaphoreSubmitInfo offScreenSignalSemaphoreSubmitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	offScreenSignalSemaphoreSubmitInfo.pNext = nullptr;
	offScreenSignalSemaphoreSubmitInfo.value = 0u; // Optional: ignored since this isn't a timeline semaphore
	offScreenSignalSemaphoreSubmitInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	offScreenSignalSemaphoreSubmitInfo.deviceIndex = 0u; // replaces VkDeviceGroupSubmitInfo but we don't have that in our pNext chain so not used.

	if (activeRenderingTechnique == RenderingTechnique::FORWARD || activeRenderingTechnique == RenderingTechnique::RAY_TRACING)
	{
		// Signal the offscreenRenderingFinishedSemaphores so that the post processing step can begin
		offScreenSignalSemaphoreSubmitInfo.semaphore = frameData.offscreenRenderingFinishedSemaphores[currentFrame];
	}
	else if (activeRenderingTechnique == RenderingTechnique::DEFERRED)
	{
		// Signal geometryBufferPopulationFinishedSemaphores so that the deferred rendering pass step could begin
		offScreenSignalSemaphoreSubmitInfo.semaphore = frameData.geometryBufferPopulationFinishedSemaphores[currentFrame];
	}
	else
	{
		LOGEANDABORT("Unexpectly, activeRenderingTechnique is neither FORWARD, RAY_TRACING or DEFERRED.");
	}

	VkSubmitInfo2 offscreenPassSubmitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	offscreenPassSubmitInfo.pNext = nullptr;
	offscreenPassSubmitInfo.flags = 0u;
	offscreenPassSubmitInfo.waitSemaphoreInfoCount = 1u;
	offscreenPassSubmitInfo.pWaitSemaphoreInfos = &offScreenWaitSemaphoreSubmitInfo;
	offscreenPassSubmitInfo.commandBufferInfoCount = 1u;
	offscreenPassSubmitInfo.pCommandBufferInfos = &offscreenCommandBufferSubmitInfo;
	offscreenPassSubmitInfo.signalSemaphoreInfoCount = 1u;
	offscreenPassSubmitInfo.pSignalSemaphoreInfos = &offScreenSignalSemaphoreSubmitInfo;

	// Deferred shading pass
	if (activeRenderingTechnique == RenderingTechnique::DEFERRED)
	{
		frameData.commandBuffers[currentFrame][3]->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);
		frameData.commandBuffers[currentFrame][3]->beginRenderPass(*deferredShadingRenderPass.renderPass, *(frameData.deferredShadingFramebuffers[currentFrame]), swapchain->getProperties().imageExtent, deferredShadingFramebufferClearValues, VK_SUBPASS_CONTENTS_INLINE);

		initiateDeferredShadingPass();

		frameData.commandBuffers[currentFrame][3]->endRenderPass();
		frameData.commandBuffers[currentFrame][3]->end();
	}

	// This is outside of if statement above so that it could be conditionally added to the submit info buffer later in this method
	VkCommandBufferSubmitInfo deferredShadingCommandBufferSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	deferredShadingCommandBufferSubmitInfo.pNext = nullptr;
	deferredShadingCommandBufferSubmitInfo.commandBuffer = frameData.commandBuffers[currentFrame][3]->getHandle();
	deferredShadingCommandBufferSubmitInfo.deviceMask = 0u;

	VkSemaphoreSubmitInfo deferredShadingWaitSemaphoreSubmitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	deferredShadingWaitSemaphoreSubmitInfo.pNext = nullptr;
	deferredShadingWaitSemaphoreSubmitInfo.semaphore = frameData.geometryBufferPopulationFinishedSemaphores[currentFrame];
	deferredShadingWaitSemaphoreSubmitInfo.value = 0u; // Optional: ignored since this isn't a timeline semaphore
	deferredShadingWaitSemaphoreSubmitInfo.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	deferredShadingWaitSemaphoreSubmitInfo.deviceIndex = 0u; // replaces VkDeviceGroupSubmitInfo but we don't have that in our pNext chain so not used.

	VkSemaphoreSubmitInfo deferredShadingSignalSemaphoreSubmitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	deferredShadingSignalSemaphoreSubmitInfo.pNext = nullptr;
	deferredShadingSignalSemaphoreSubmitInfo.semaphore = frameData.offscreenRenderingFinishedSemaphores[currentFrame];
	deferredShadingSignalSemaphoreSubmitInfo.value = 0u; // Optional: ignored since this isn't a timeline semaphore
	deferredShadingSignalSemaphoreSubmitInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	deferredShadingSignalSemaphoreSubmitInfo.deviceIndex = 0u; // replaces VkDeviceGroupSubmitInfo but we don't have that in our pNext chain so not used.

	VkSubmitInfo2 deferredShadingPassSubmitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	deferredShadingPassSubmitInfo.pNext = nullptr;
	deferredShadingPassSubmitInfo.flags = 0u;
	deferredShadingPassSubmitInfo.waitSemaphoreInfoCount = 1u;
	deferredShadingPassSubmitInfo.pWaitSemaphoreInfos = &deferredShadingWaitSemaphoreSubmitInfo;
	deferredShadingPassSubmitInfo.commandBufferInfoCount = 1u;
	deferredShadingPassSubmitInfo.pCommandBufferInfos = &deferredShadingCommandBufferSubmitInfo;
	deferredShadingPassSubmitInfo.signalSemaphoreInfoCount = 1u;
	deferredShadingPassSubmitInfo.pSignalSemaphoreInfos = &deferredShadingSignalSemaphoreSubmitInfo;

	// Begin command buffer for the post process (TAA resolve) pass
	frameData.commandBuffers[currentFrame][1]->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);

	VkImageSubresourceRange subresourceRange = {};
	subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	subresourceRange.baseMipLevel = 0u;
	subresourceRange.levelCount = 1u;
	subresourceRange.baseArrayLayer = 0u;
	subresourceRange.layerCount = 1u;

	// Order the previous frame's history copy against the history reads below. The history image is written by
	// the copy in an earlier submission, so a semaphore cannot order it; a barrier does since submissions to a
	// queue are ordered.
	VkImageMemoryBarrier2 historyReadBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	historyReadBarrier.pNext = nullptr;
	historyReadBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	historyReadBarrier.srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
	historyReadBarrier.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
	historyReadBarrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
	historyReadBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
	historyReadBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
	historyReadBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	historyReadBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	historyReadBarrier.image = historyImageView->getImage()->getHandle();
	historyReadBarrier.subresourceRange = subresourceRange;

	VkDependencyInfo historyReadDependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	historyReadDependencyInfo.pNext = nullptr;
	historyReadDependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
	historyReadDependencyInfo.memoryBarrierCount = 0u;
	historyReadDependencyInfo.pMemoryBarriers = nullptr;
	historyReadDependencyInfo.bufferMemoryBarrierCount = 0u;
	historyReadDependencyInfo.pBufferMemoryBarriers = nullptr;
	historyReadDependencyInfo.imageMemoryBarrierCount = 1u;
	historyReadDependencyInfo.pImageMemoryBarriers = &historyReadBarrier;

	vkCmdPipelineBarrier2KHR(frameData.commandBuffers[currentFrame][1]->getHandle(), &historyReadDependencyInfo);

	// The resolve pass runs unconditionally: when TAA is disabled it simply copies the scene color through to the
	// post process image, which is the image that gets presented
	frameData.commandBuffers[currentFrame][1]->beginRenderPass(*postRenderPass.renderPass, *(frameData.postProcessFramebuffers[currentFrame]), swapchain->getProperties().imageExtent, {}, VK_SUBPASS_CONTENTS_INLINE);
	postProcess();
	frameData.commandBuffers[currentFrame][1]->endRenderPass();

	// End command buffer for post process pass
	frameData.commandBuffers[currentFrame][1]->end();

	// Wait on postProcess pass to complete before copy operations
	// I have setup a subpass dependency to ensure that the render pass waits for the swapchain to finish reading from the image before accessing it
	// hence I don't need to set the wait stages to VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT 0`
	VkCommandBufferSubmitInfo postProcessCommandBufferSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	postProcessCommandBufferSubmitInfo.pNext = nullptr;
	postProcessCommandBufferSubmitInfo.commandBuffer = frameData.commandBuffers[currentFrame][1]->getHandle();
	postProcessCommandBufferSubmitInfo.deviceMask = 0u;

	VkSemaphoreSubmitInfo postProcessWaitSemaphoreSubmitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	postProcessWaitSemaphoreSubmitInfo.pNext = nullptr;
	postProcessWaitSemaphoreSubmitInfo.semaphore = frameData.offscreenRenderingFinishedSemaphores[currentFrame];
	postProcessWaitSemaphoreSubmitInfo.value = 0u; // Optional: ignored since this isn't a timeline semaphore
	// The resolve pass samples the scene color and velocity images in the fragment shader, so the wait has to cover
	// the vertex and fragment stages rather than only color attachment output
	postProcessWaitSemaphoreSubmitInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	postProcessWaitSemaphoreSubmitInfo.deviceIndex = 0u; // replaces VkDeviceGroupSubmitInfo but we don't have that in our pNext chain so not used.

	VkSemaphoreSubmitInfo postProcessSignalSemaphoreSubmitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	postProcessSignalSemaphoreSubmitInfo.pNext = nullptr;
	postProcessSignalSemaphoreSubmitInfo.semaphore = frameData.postProcessRenderingFinishedSemaphores[currentFrame];
	postProcessSignalSemaphoreSubmitInfo.value = 0u; // Optional: ignored since this isn't a timeline semaphore
	postProcessSignalSemaphoreSubmitInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	postProcessSignalSemaphoreSubmitInfo.deviceIndex = 0u; // replaces VkDeviceGroupSubmitInfo but we don't have that in our pNext chain so not used.

	VkSubmitInfo2 postProcessPassSubmitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	postProcessPassSubmitInfo.pNext = nullptr;
	postProcessPassSubmitInfo.flags = 0u;
	postProcessPassSubmitInfo.waitSemaphoreInfoCount = 1u;
	postProcessPassSubmitInfo.pWaitSemaphoreInfos = &postProcessWaitSemaphoreSubmitInfo;
	postProcessPassSubmitInfo.commandBufferInfoCount = 1u;
	postProcessPassSubmitInfo.pCommandBufferInfos = &postProcessCommandBufferSubmitInfo;
	postProcessPassSubmitInfo.signalSemaphoreInfoCount = 1u;
	postProcessPassSubmitInfo.pSignalSemaphoreInfos = &postProcessSignalSemaphoreSubmitInfo;

	// Begin command buffer for the post process output copies, the UI composite and the presentation copy
	frameData.commandBuffers[currentFrame][2]->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);

	// Prepare the current swapchain as a transfer destination
	VkImageMemoryBarrier2 transitionSwapchainLayoutBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	transitionSwapchainLayoutBarrier.pNext = nullptr;
	transitionSwapchainLayoutBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT; // Wait for all reads during and before transfers before we write to it during the transfer phase
	transitionSwapchainLayoutBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
	transitionSwapchainLayoutBarrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
	transitionSwapchainLayoutBarrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
	transitionSwapchainLayoutBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	transitionSwapchainLayoutBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	transitionSwapchainLayoutBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionSwapchainLayoutBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionSwapchainLayoutBarrier.image = swapchain->getImages()[swapchainImageIndex]->getHandle();
	transitionSwapchainLayoutBarrier.subresourceRange = subresourceRange;

	// Prepare the historyImage as a transfer destination
	VkImageMemoryBarrier2 transitionHistoryImageLayoutBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	transitionHistoryImageLayoutBarrier.pNext = nullptr;
	transitionHistoryImageLayoutBarrier.srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT; // Wait for the resolve pass to finish reading the history
	transitionHistoryImageLayoutBarrier.srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
	transitionHistoryImageLayoutBarrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
	transitionHistoryImageLayoutBarrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
	transitionHistoryImageLayoutBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
	transitionHistoryImageLayoutBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	transitionHistoryImageLayoutBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionHistoryImageLayoutBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionHistoryImageLayoutBarrier.image = historyImageView->getImage()->getHandle();
	transitionHistoryImageLayoutBarrier.subresourceRange = subresourceRange;

	// The post process image holds the resolve output and is the source of both the history snapshot and the copy
	// to the swapchain image. The write being synchronized against is the layout transition performed at the end of
	// the resolve render pass, which is covered by the global memory access mask rather than by the color
	// attachment write scope alone.
	VkImageMemoryBarrier2 postProcessImageLayoutBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	postProcessImageLayoutBarrier.pNext = nullptr;
	postProcessImageLayoutBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	postProcessImageLayoutBarrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
	postProcessImageLayoutBarrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
	postProcessImageLayoutBarrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
	postProcessImageLayoutBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
	postProcessImageLayoutBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
	postProcessImageLayoutBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	postProcessImageLayoutBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	postProcessImageLayoutBarrier.image = postProcessImageView->getImage()->getHandle();
	postProcessImageLayoutBarrier.subresourceRange = subresourceRange;

	std::vector<VkImageMemoryBarrier2> transitionImageBarriersForWrites{ transitionSwapchainLayoutBarrier, postProcessImageLayoutBarrier };
	if (taaActive)
	{
		transitionImageBarriersForWrites.push_back(transitionHistoryImageLayoutBarrier);
	}

	VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dependencyInfo.pNext = nullptr;
	dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
	dependencyInfo.memoryBarrierCount = 0u;
	dependencyInfo.pMemoryBarriers = nullptr;
	dependencyInfo.bufferMemoryBarrierCount = 0u;
	dependencyInfo.pBufferMemoryBarriers = nullptr;
	dependencyInfo.imageMemoryBarrierCount = to_u32(transitionImageBarriersForWrites.size());
	dependencyInfo.pImageMemoryBarriers = transitionImageBarriersForWrites.data();

	vkCmdPipelineBarrier2KHR(frameData.commandBuffers[currentFrame][2]->getHandle(), &dependencyInfo);

	VkImageCopy outputImageCopyRegion{};
	outputImageCopyRegion.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
	outputImageCopyRegion.srcOffset = { 0, 0, 0 };
	outputImageCopyRegion.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
	outputImageCopyRegion.dstOffset = { 0, 0, 0 };
	outputImageCopyRegion.extent = { swapchain->getProperties().imageExtent.width, swapchain->getProperties().imageExtent.height, 1u };

	// Snapshot the resolved image before the UI is composited over it; the history must only ever contain scene
	// color, otherwise moving windows leave trails behind
	if (taaActive)
	{
		vkCmdCopyImage(frameData.commandBuffers[currentFrame][2]->getHandle(), postProcessImageView->getImage()->getHandle(), VK_IMAGE_LAYOUT_GENERAL, historyImageView->getImage()->getHandle(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &outputImageCopyRegion);
	}

	// Store the transforms used by this frame so next frame's velocity buffer can reproject against them
	VkBufferCopy cameraBufferCopyRegion{};
	cameraBufferCopyRegion.srcOffset = 0ull;
	cameraBufferCopyRegion.dstOffset = 0ull;
	cameraBufferCopyRegion.size = sizeof(CameraData);
	vkCmdCopyBuffer(frameData.commandBuffers[currentFrame][2]->getHandle(), cameraBuffer->getHandle(), previousFrameCameraBuffer->getHandle(), 1, &cameraBufferCopyRegion);

	VkBufferCopy objectBufferCopyRegion{};
	objectBufferCopyRegion.srcOffset = 0ull;
	objectBufferCopyRegion.dstOffset = 0ull;
	objectBufferCopyRegion.size = sizeof(ObjInstance) * maxObjInstanceCount;
	vkCmdCopyBuffer(frameData.commandBuffers[currentFrame][2]->getHandle(), objInstanceBuffer->getHandle(), previousFrameObjInstanceBuffer->getHandle(), 1, &objectBufferCopyRegion);

	// Composite the UI over the resolved image, after the history snapshot
	frameData.commandBuffers[currentFrame][2]->beginRenderPass(*postProcessUiRenderPass.renderPass, *(frameData.postProcessFramebuffers[currentFrame]), swapchain->getProperties().imageExtent, {}, VK_SUBPASS_CONTENTS_INLINE);
	ImGui::Render();
	ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), frameData.commandBuffers[currentFrame][2]->getHandle());
	frameData.commandBuffers[currentFrame][2]->endRenderPass();

	// Make the composited image readable by the presentation copy and return the history image to the layout the
	// resolve pass expects on the next frame. As above, the end of render pass layout transition is part of the
	// write being synchronized against.
	VkImageMemoryBarrier2 postProcessImageReadBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	postProcessImageReadBarrier.pNext = nullptr;
	postProcessImageReadBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	postProcessImageReadBarrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
	postProcessImageReadBarrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
	postProcessImageReadBarrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
	postProcessImageReadBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
	postProcessImageReadBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
	postProcessImageReadBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	postProcessImageReadBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	postProcessImageReadBarrier.image = postProcessImageView->getImage()->getHandle();
	postProcessImageReadBarrier.subresourceRange = subresourceRange;

	// Transition the history image back to the general layout
	transitionHistoryImageLayoutBarrier.pNext = nullptr;
	transitionHistoryImageLayoutBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT; // Wait on transfer to finish
	transitionHistoryImageLayoutBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
	transitionHistoryImageLayoutBarrier.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
	transitionHistoryImageLayoutBarrier.dstAccessMask = VK_ACCESS_2_NONE;
	transitionHistoryImageLayoutBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	transitionHistoryImageLayoutBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
	transitionHistoryImageLayoutBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionHistoryImageLayoutBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionHistoryImageLayoutBarrier.image = historyImageView->getImage()->getHandle();
	transitionHistoryImageLayoutBarrier.subresourceRange = subresourceRange;

	std::vector<VkImageMemoryBarrier2> transitionImageBarriers{ postProcessImageReadBarrier };
	if (taaActive)
	{
		transitionImageBarriers.push_back(transitionHistoryImageLayoutBarrier);
	}
	dependencyInfo.pNext = nullptr;
	dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
	dependencyInfo.memoryBarrierCount = 0u;
	dependencyInfo.pMemoryBarriers = nullptr;
	dependencyInfo.bufferMemoryBarrierCount = 0u;
	dependencyInfo.pBufferMemoryBarriers = nullptr;
	dependencyInfo.imageMemoryBarrierCount = to_u32(transitionImageBarriers.size());
	dependencyInfo.pImageMemoryBarriers = transitionImageBarriers.data();

	vkCmdPipelineBarrier2KHR(frameData.commandBuffers[currentFrame][2]->getHandle(), &dependencyInfo);

	// Copy the resolved image (now including the UI) to the swapchain image
	vkCmdCopyImage(frameData.commandBuffers[currentFrame][2]->getHandle(), postProcessImageView->getImage()->getHandle(), VK_IMAGE_LAYOUT_GENERAL, swapchain->getImages()[swapchainImageIndex]->getHandle(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &outputImageCopyRegion);

	// Transition the current swapchain image for presentation
	transitionSwapchainLayoutBarrier.pNext = nullptr;
	transitionSwapchainLayoutBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT; // Wait for transfer to finish
	transitionSwapchainLayoutBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
	transitionSwapchainLayoutBarrier.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT; // There was a validation error when VK_PIPELINE_STAGE_2_NONE is used, might be a validation bug but this should be equivalent
	transitionSwapchainLayoutBarrier.dstAccessMask = VK_ACCESS_2_NONE;
	transitionSwapchainLayoutBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	transitionSwapchainLayoutBarrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
	transitionSwapchainLayoutBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionSwapchainLayoutBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionSwapchainLayoutBarrier.image = swapchain->getImages()[swapchainImageIndex]->getHandle();
	transitionSwapchainLayoutBarrier.subresourceRange = subresourceRange;

	dependencyInfo.pNext = nullptr;
	dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
	dependencyInfo.memoryBarrierCount = 0u;
	dependencyInfo.pMemoryBarriers = nullptr;
	dependencyInfo.bufferMemoryBarrierCount = 0u;
	dependencyInfo.pBufferMemoryBarriers = nullptr;
	dependencyInfo.imageMemoryBarrierCount = 1u;
	dependencyInfo.pImageMemoryBarriers = &transitionSwapchainLayoutBarrier;

	vkCmdPipelineBarrier2KHR(frameData.commandBuffers[currentFrame][2]->getHandle(), &dependencyInfo);

	// Keep the remembered jitter in sync with the image that was just stored as history
	previousTaaJitter = postProcessPushConstants.currentJitter;

	// End command buffer for copy operations
	frameData.commandBuffers[currentFrame][2]->end();

	// Wait on post process pass before doing any transfer on resources written to during the previous stages
	VkCommandBufferSubmitInfo outputImageTransferCommandBufferSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	outputImageTransferCommandBufferSubmitInfo.pNext = nullptr;
	outputImageTransferCommandBufferSubmitInfo.commandBuffer = frameData.commandBuffers[currentFrame][2]->getHandle();
	outputImageTransferCommandBufferSubmitInfo.deviceMask = 0u;

	VkSemaphoreSubmitInfo outputImageTransferWaitSemaphoreSubmitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	outputImageTransferWaitSemaphoreSubmitInfo.pNext = nullptr;
	outputImageTransferWaitSemaphoreSubmitInfo.semaphore = frameData.postProcessRenderingFinishedSemaphores[currentFrame];
	outputImageTransferWaitSemaphoreSubmitInfo.value = 0ull; // Optional: ignored since this isn't a timeline semaphore
	outputImageTransferWaitSemaphoreSubmitInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	outputImageTransferWaitSemaphoreSubmitInfo.deviceIndex = 0u; // replaces VkDeviceGroupSubmitInfo but we don't have that in our pNext chain so not used.

	VkSemaphoreSubmitInfo outputImageTransferSemaphoreSubmitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	outputImageTransferSemaphoreSubmitInfo.pNext = nullptr;
	outputImageTransferSemaphoreSubmitInfo.semaphore = frameData.outputImageCopyFinishedSemaphores[swapchainImageIndex];
	outputImageTransferSemaphoreSubmitInfo.value = 0ull; // Optional: ignored since this isn't a timeline semaphore
	outputImageTransferSemaphoreSubmitInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	outputImageTransferSemaphoreSubmitInfo.deviceIndex = 0u; // replaces VkDeviceGroupSubmitInfo but we don't have that in our pNext chain so not used.

	VkSubmitInfo2 outputImageTransferPassSubmitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	outputImageTransferPassSubmitInfo.pNext = nullptr;
	outputImageTransferPassSubmitInfo.flags = 0u;
	outputImageTransferPassSubmitInfo.waitSemaphoreInfoCount = 1u;
	outputImageTransferPassSubmitInfo.pWaitSemaphoreInfos = &outputImageTransferWaitSemaphoreSubmitInfo;
	outputImageTransferPassSubmitInfo.commandBufferInfoCount = 1u;
	outputImageTransferPassSubmitInfo.pCommandBufferInfos = &outputImageTransferCommandBufferSubmitInfo;
	outputImageTransferPassSubmitInfo.signalSemaphoreInfoCount = 1u;
	outputImageTransferPassSubmitInfo.pSignalSemaphoreInfos = &outputImageTransferSemaphoreSubmitInfo;

	// Submit all command buffers
	std::vector<VkSubmitInfo2> submitInfo;
	submitInfo.push_back(offscreenPassSubmitInfo);
	if (activeRenderingTechnique == RenderingTechnique::DEFERRED)
	{
		submitInfo.push_back(deferredShadingPassSubmitInfo);
	}
	submitInfo.push_back(postProcessPassSubmitInfo);
	submitInfo.push_back(outputImageTransferPassSubmitInfo);

	VK_CHECK(vkQueueSubmit2KHR(m_graphicsQueue->getHandle(), to_u32(submitInfo.size()), submitInfo.data(), frameData.inFlightFences[currentFrame]));

	VkPresentInfoKHR presentInfo{ VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
	presentInfo.waitSemaphoreCount = 1u;
	presentInfo.pWaitSemaphores = &frameData.outputImageCopyFinishedSemaphores[swapchainImageIndex];

	std::array<VkSwapchainKHR, 1> swapchains{ swapchain->getHandle() };
	presentInfo.swapchainCount = to_u32(swapchains.size());
	presentInfo.pSwapchains = swapchains.data();

	presentInfo.pImageIndices = &swapchainImageIndex;

	result = vkQueuePresentKHR(m_presentQueue->getHandle(), &presentInfo);
	if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR)
	{
		recreateSwapchain();
	}
	else if (result != VK_SUCCESS)
	{
		LOGEANDABORT("Failed to present swap chain image!");
	}

	currentFrame = (currentFrame + 1) % maxFramesInFlight;
}

// TODO: this totally does not work and needs an entire overhaul, also need to handle recreate for raytracing
void MainApp::recreateSwapchain()
{
	LOGEANDABORT("Swapchain recreation is not supported");
	// TODO: update window width and high variables on window resize callback??
	// TODO: enable the imagesInFlight check in the update() function and resolve the swapchain recreation bug
	device->waitIdle();
	cleanupSwapchain();

	createSwapchain();
	setupCamera();
	createMainRenderPass();
	createPostRenderPass();
	createPostProcessUiRenderPass();
	createMrtGeometryBufferRenderPass();
	createDeferredShadingRenderPass();
	createMainRasterizationPipeline();
	createPostProcessingPipeline();
	createPbrRasterizationPipeline();
	createMrtGeometryBufferPipeline();
	createDeferredShadingPipeline();
	//createModelAnimationComputePipeline();
	createDepthResources();
	createFramebuffers();
	createCommandBuffers();
	createUniformBuffers();
	createSSBOs();
	createDescriptorPool();
	createDescriptorSets();
	updateRaytracingDescriptorSet();
	createSceneInstances();

	imagesInFlight.resize(swapchain->getImages().size(), VK_NULL_HANDLE);
}

void MainApp::handleInputEvents(const InputEvent &inputEvent)
{
	ImGuiIO &io = ImGui::GetIO();
	if (io.WantCaptureMouse) return;

	cameraController->handleInputEvents(inputEvent);
}

void MainApp::handleFocusChange(bool isFocused)
{
	Application::handleFocusChange(isFocused);

	if (!isFocused && cameraController)
	{
		cameraController->resetInput();
	}
}

/* Private methods start here */

void MainApp::drawImGuiInterface()
{
	ImGui_ImplVulkan_NewFrame();
	ImGui_ImplGlfw_NewFrame();
	ImGui::NewFrame();

	bool changed{ false };
	glm::vec3 position = cameraController->getCamera()->getPosition();
	glm::vec3 center = cameraController->getCamera()->getCenter();
	float fovy = cameraController->getCamera()->getFovY();

	// Creating UI
	// TODO stop using default debug window and use begin/end to control the window; we would need to create a separate class altogether
	// ImGui::Begin();
	if (ImGui::BeginTabBar("Main Tab"))
	{
		if (ImGui::BeginTabItem("Scene"))
		{
			int selectedRenderingTechnique = static_cast<int>(activeRenderingTechnique);
			std::ostringstream oss;
			oss.str(""); oss << "Forward Rendering";
			changed |= ImGui::RadioButton(oss.str().c_str(), &selectedRenderingTechnique, static_cast<int>(RenderingTechnique::FORWARD));
			ImGui::SameLine();
			oss.str(""); oss << "Ray Tracing";
			changed |= ImGui::RadioButton(oss.str().c_str(), &selectedRenderingTechnique, static_cast<int>(RenderingTechnique::RAY_TRACING));
			ImGui::SameLine();
			oss.str(""); oss << "Deferred Rendering";
			changed |= ImGui::RadioButton(oss.str().c_str(), &selectedRenderingTechnique, static_cast<int>(RenderingTechnique::DEFERRED));

			changed |= ImGui::Checkbox("Temporal anti-aliasing enabled (Forward rendering only)", &temporalAntiAliasingEnabled);
			if (changed)
			{
				activeRenderingTechnique = static_cast<RenderingTechnique>(selectedRenderingTechnique);
				resetFrameSinceViewChange();
				changed = false;
			}

			// Shared display exposure for every rendering technique; the post-process resolve applies it
			changed |= ImGui::SliderFloat("Global brightness", &postProcessPushConstants.brightness, 0.05f, 10.0f, "%.2f");
			if (changed)
			{
				resetFrameSinceViewChange();
				changed = false;
			}

			ImGui::Text("Position");
			ImGui::SameLine();
			ImGui::InputFloat3("##Position", &position.x);
			changed |= ImGui::IsItemDeactivatedAfterEdit();
			if (changed)
			{
				cameraController->getCamera()->setPosition(position);
				changed = false;
			}
			ImGui::Text("Center");
			ImGui::SameLine();
			ImGui::InputFloat3("##Center", &center.x);
			changed |= ImGui::IsItemDeactivatedAfterEdit();
			if (changed)
			{
				cameraController->getCamera()->setCenter(center);
				changed = false;
			}
			ImGui::Text("FOV");
			ImGui::SameLine();
			changed |= ImGui::DragFloat("##FOV", &fovy, 1.0f, 1.0f, 179.0f, "%.3f", 0);
			if (changed)
			{
				cameraController->getCamera()->setFovY(fovy);
				changed = false;
			}

			ImGui::EndTabItem();
		}

		if (ImGui::BeginTabItem("Environment"))
		{
			for (int lightIndex = 0; lightIndex < sceneLights.size(); ++lightIndex)
			{
				std::ostringstream oss;
				oss << "Light " << lightIndex;
				if (ImGui::CollapsingHeader(oss.str().c_str()))
				{
					oss.str(""); oss << "Point" << "##" << lightIndex;
					changed |= ImGui::RadioButton(oss.str().c_str(), &sceneLights[lightIndex].type, 0);
					ImGui::SameLine();
					oss.str(""); oss << "Directional" << "##" << lightIndex;
					changed |= ImGui::RadioButton(oss.str().c_str(), &sceneLights[lightIndex].type, 1);

					oss.str(""); oss << "Position" << "##" << lightIndex;
					changed |= ImGui::SliderFloat3(oss.str().c_str(), &(sceneLights[lightIndex].position.x), -50.f, 50.f);
					oss.str(""); oss << "Intensity" << "##" << lightIndex;
					changed |= ImGui::SliderFloat(oss.str().c_str(), &sceneLights[lightIndex].intensity, 0.f, 250.f);
					oss.str(""); oss << "Rotation" << "##" << lightIndex;
					changed |= ImGui::SliderFloat2(oss.str().c_str(), &(sceneLights[lightIndex].rotation.x), 0.0f, 360.0f);
				}
			}

			if (changed)
			{
				haveLightsUpdated = true;
				resetFrameSinceViewChange();
				changed = false;
			}

			ImGui::EndTabItem();
		}

		ImGui::EndTabBar();
	}
	// ImGui::End();

	// ImGui::ShowDemoWindow();
}

void MainApp::animateWusonInstances()
{
	const uint64_t startingIndex{ 2 }; // The first wuson instance is the third instance
	const int64_t wusonInstanceCount{
		std::count_if(objInstances.begin(), objInstances.end(), [this](ObjInstance i) { return i.objIndex == getObjModelIndex(defaultObjModelFilePath + "wuson.obj"); })
	};
	if (wusonInstanceCount == 0)
	{
		LOGW("No wuson instances found to animate");
		return;
	}

	const float deltaAngle = 6.28318530718f / static_cast<float>(wusonInstanceCount);
	const float wusonLength = 3.f;
	const float radius = wusonLength / (2.f * sin(deltaAngle / 2.0f));
	const float time = std::chrono::duration<float, std::chrono::seconds::period>(drawingTimer->elapsed()).count();
	const float offset = time * 0.5f;

	for (uint64_t i = startingIndex; i < startingIndex + wusonInstanceCount; i++)
	{
		objInstances[i].transform = glm::rotate(glm::mat4(1.0f), i * deltaAngle + offset, glm::vec3(0.0f, 1.0f, 0.0f)) * glm::translate(glm::mat4{ 1.0 }, glm::vec3(radius, 0.f, 0.f));
		objInstances[i].transformIT = glm::transpose(glm::inverse(objInstances[i].transform));
	}

	// Update the transformation for the wuson instances
	void *mappedData = objInstanceBuffer->map();
	ObjInstance *objectSSBO = static_cast<ObjInstance *>(mappedData);
	for (int i = startingIndex; i < startingIndex + wusonInstanceCount; i++)
	{
		objectSSBO[i].transform = objInstances[i].transform;
		objectSSBO[i].transformIT = objInstances[i].transformIT;
	}
	objInstanceBuffer->unmap();
	objInstanceBuffer->flush();
}

void MainApp::animateWithCompute()
{
	// TODO: we might require a buffer memory barrier similar to the code in the other compute workflows
	const uint64_t wusonModelIndex{ getObjModelIndex(defaultObjModelFilePath + "wuson.obj") };

	computePushConstants.indexCount = objModelRenderingDataList[wusonModelIndex].indicesCount;
	computePushConstants.time = std::chrono::duration<float, std::chrono::seconds::period>(drawingTimer->elapsed()).count();

	PipelineData &pipelineData = pipelines.computeModelAnimation;
	vkCmdBindPipeline(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData.pipeline->getBindPoint(), pipelineData.pipeline->getHandle());
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 0, 1, &objectDescriptorSet->getHandle(), 0, nullptr);
	vkCmdPushConstants(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData.pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ComputePushConstants), &computePushConstants);
	vkCmdDispatch(frameData.commandBuffers[currentFrame][0]->getHandle(), objModelRenderingDataList[wusonModelIndex].indicesCount / m_workGroupSize, 1u, 1u);
}

void MainApp::computeParticles()
{
	// Acquire
	if (m_graphicsQueue->getFamilyIndex() != m_computeQueue->getFamilyIndex())
	{
		LOGEANDABORT("Gotta verify this logic since we have assumed that computeQueue == graphicsQueue so far");
		VkBufferMemoryBarrier2 bufferMemoryBarrier{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
		bufferMemoryBarrier.srcAccessMask = VK_ACCESS_2_NONE;
		bufferMemoryBarrier.dstAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
		bufferMemoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
		bufferMemoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		bufferMemoryBarrier.srcQueueFamilyIndex = m_graphicsQueue->getFamilyIndex();
		bufferMemoryBarrier.dstQueueFamilyIndex = m_computeQueue->getFamilyIndex();
		bufferMemoryBarrier.buffer = particleBuffer->getHandle();
		bufferMemoryBarrier.offset = 0ull;
		bufferMemoryBarrier.size = particleBufferSize;

		VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dependencyInfo.pNext = nullptr;
		dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
		dependencyInfo.memoryBarrierCount = 0u;
		dependencyInfo.pMemoryBarriers = nullptr;
		dependencyInfo.bufferMemoryBarrierCount = 1u;
		dependencyInfo.pBufferMemoryBarriers = &bufferMemoryBarrier;
		dependencyInfo.imageMemoryBarrierCount = 0u;
		dependencyInfo.pImageMemoryBarriers = nullptr;

		vkCmdPipelineBarrier2KHR(frameData.commandBuffers[currentFrame][0]->getHandle(), &dependencyInfo);
	}

	// First pass: Calculate particle movement
	vkCmdBindPipeline(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelines.computeParticleCalculate.pipeline->getBindPoint(), pipelines.computeParticleCalculate.pipeline->getHandle());
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelines.computeParticleCalculate.pipeline->getBindPoint(), pipelines.computeParticleCalculate.pipelineState->getPipelineLayout().getHandle(), 0u, 1u, &particleComputeDescriptorSet->getHandle(), 0u, nullptr);
	vkCmdPushConstants(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelines.computeParticleCalculate.pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(ComputeParticlesPushConstants), &computeParticlesPushConstants);
	vkCmdDispatch(frameData.commandBuffers[currentFrame][0]->getHandle(), to_u32(computeParticlesPushConstants.particleCount / m_workGroupSize) + 1u, 1u, 1u);

	// Add memory barrier to ensure that the computer shader has finished writing to the buffer
	VkMemoryBarrier2 memoryBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
	memoryBarrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
	memoryBarrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
	memoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	memoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

	VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dependencyInfo.pNext = nullptr;
	dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
	dependencyInfo.memoryBarrierCount = 1u;
	dependencyInfo.pMemoryBarriers = &memoryBarrier;
	dependencyInfo.bufferMemoryBarrierCount = 0u;
	dependencyInfo.pBufferMemoryBarriers = nullptr;
	dependencyInfo.imageMemoryBarrierCount = 0u;
	dependencyInfo.pImageMemoryBarriers = nullptr;

	vkCmdPipelineBarrier2KHR(frameData.commandBuffers[currentFrame][0]->getHandle(), &dependencyInfo);

	// Second pass: Integrate particles
	vkCmdBindPipeline(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelines.computeParticleIntegrate.pipeline->getBindPoint(), pipelines.computeParticleIntegrate.pipeline->getHandle());
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelines.computeParticleIntegrate.pipeline->getBindPoint(), pipelines.computeParticleIntegrate.pipelineState->getPipelineLayout().getHandle(), 0u, 1u, &particleComputeDescriptorSet->getHandle(), 0u, nullptr);
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelines.computeParticleIntegrate.pipeline->getBindPoint(), pipelines.computeParticleIntegrate.pipelineState->getPipelineLayout().getHandle(), 1u, 1u, &objectDescriptorSet->getHandle(), 0u, nullptr);
	vkCmdPushConstants(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelines.computeParticleIntegrate.pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(ComputeParticlesPushConstants), &computeParticlesPushConstants);
	vkCmdDispatch(frameData.commandBuffers[currentFrame][0]->getHandle(), to_u32(computeParticlesPushConstants.particleCount / m_workGroupSize) + 1u, 1u, 1u); // round up invocation

	// Release
	if (m_graphicsQueue->getFamilyIndex() != m_computeQueue->getFamilyIndex())
	{
		LOGEANDABORT("Gotta verify this logic since we have assumed that computeQueue == graphicsQueue so far");
		VkBufferMemoryBarrier2 bufferMemoryBarrier{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
		bufferMemoryBarrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
		bufferMemoryBarrier.dstAccessMask = VK_ACCESS_2_NONE;
		bufferMemoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		bufferMemoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT; // TODO: is this correct
		bufferMemoryBarrier.srcQueueFamilyIndex = m_computeQueue->getFamilyIndex();
		bufferMemoryBarrier.dstQueueFamilyIndex = m_graphicsQueue->getFamilyIndex();
		bufferMemoryBarrier.buffer = particleBuffer->getHandle();
		bufferMemoryBarrier.offset = 0ull;
		bufferMemoryBarrier.size = particleBufferSize;

		VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dependencyInfo.pNext = nullptr;
		dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
		dependencyInfo.memoryBarrierCount = 0u;
		dependencyInfo.pMemoryBarriers = nullptr;
		dependencyInfo.bufferMemoryBarrierCount = 1u;
		dependencyInfo.pBufferMemoryBarriers = &bufferMemoryBarrier;
		dependencyInfo.imageMemoryBarrierCount = 0u;
		dependencyInfo.pImageMemoryBarriers = nullptr;

		vkCmdPipelineBarrier2KHR(frameData.commandBuffers[currentFrame][0]->getHandle(), &dependencyInfo);
	}
}

void MainApp::renderNode(PipelineData *pipelineData, vulkr::gltf::Node *node, uint32_t instanceIndex, uint32_t modelIndex, AlphaMaskFilter alphaMaskFilter, bool doubleSided)
{
	GltfModelRenderingData &gltfModelRenderingData = gltfModelRenderingDataList[modelIndex];
	if (node->mesh)
	{
		// Render mesh primitives
		for (vulkr::gltf::Primitive *primitive : node->mesh->primitives)
		{
			const bool isAlphaMasked = primitive->material.alphaMode == vulkr::gltf::Material::ALPHAMODE_MASK;
			if ((alphaMaskFilter == AlphaMaskFilter::OPAQUE_ONLY && isAlphaMasked) ||
				(alphaMaskFilter == AlphaMaskFilter::MASKED_ONLY && !isAlphaMasked))
			{
				continue;
			}

			// Double-sided materials use the no-cull pipeline; everything else stays back-face culled
			if (primitive->material.doubleSided != doubleSided)
			{
				continue;
			}

			std::vector<VkDescriptorSet> descriptorSets;
			if (activeRenderingTechnique == RenderingTechnique::FORWARD)
			{
				descriptorSets =
				{
					globalDescriptorSet->getHandle(),
					objectDescriptorSet->getHandle(),
					primitive->material.descriptorSet,
					node->mesh->uniformBuffer.descriptorSet,
					gltfModelRenderingData.materialsBufferDescriptorSet->getHandle()
				};

				gltfPushConstants.cameraPos = cameraController->getCamera()->getPosition();
				gltfPushConstants.materialIndex = primitive->material.index;
				gltfPushConstants.lightCount = static_cast<int>(sceneLights.size());
				gltfPushConstants.jitter = taaPushConstants.jitter;
				gltfPushConstants.morphInfo = primitive->morphInfo;
				vkCmdPushConstants(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData->pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(GltfPushConstants), &gltfPushConstants);
			}
			else if (activeRenderingTechnique == RenderingTechnique::DEFERRED)
			{
				descriptorSets =
				{
					globalDescriptorSet->getHandle(),
					objectDescriptorSet->getHandle(),
					node->mesh->uniformBuffer.descriptorSet
				};

				// Only the alpha-masked pass's pipeline layout declares the per-material sampler set
				if (alphaMaskFilter == AlphaMaskFilter::MASKED_ONLY)
				{
					descriptorSets.push_back(primitive->material.descriptorSet);
				}

				const vulkr::gltf::Texture *baseColorTexture = primitive->material.pbrWorkflows.specularGlossiness
					? primitive->material.extension.diffuseTexture
					: primitive->material.baseColorTexture;

				mrtGeometryBufferPushConstants.morphInfo = primitive->morphInfo;
				mrtGeometryBufferPushConstants.materialIndex = gltfModelRenderingData.materialBufferOffset + primitive->material.index;
				mrtGeometryBufferPushConstants.baseColorTextureSet = baseColorTexture ? static_cast<int>(primitive->material.texCoordSets.baseColor) : -1;
				mrtGeometryBufferPushConstants.alphaMaskCutoff = primitive->material.alphaCutoff;
				mrtGeometryBufferPushConstants.alphaMask = primitive->material.alphaMode == vulkr::gltf::Material::ALPHAMODE_MASK ? 1 : 0;
				mrtGeometryBufferPushConstants.baseColorAlpha = primitive->material.pbrWorkflows.specularGlossiness
					? primitive->material.extension.diffuseFactor.a
					: primitive->material.baseColorFactor.a;
				// morphInfo is read by the vertex shader for morph targets, the rest by the fragment shader
				vkCmdPushConstants(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData->pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(MrtGeometryBufferPushConstants), &mrtGeometryBufferPushConstants);
			}

			vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData->pipeline->getBindPoint(), pipelineData->pipelineState->getPipelineLayout().getHandle(), 0, static_cast<uint32_t>(descriptorSets.size()), descriptorSets.data(), 0, NULL);

			if (primitive->hasIndices)
			{
				vkCmdDrawIndexed(frameData.commandBuffers[currentFrame][0]->getHandle(), primitive->indexCount, 1u, primitive->firstIndex, 0, instanceIndex);
			}
			else
			{
				vkCmdDraw(frameData.commandBuffers[currentFrame][0]->getHandle(), primitive->vertexCount, 1, primitive->firstVertex, instanceIndex);
			}
		}
	}

	for (auto child : node->children)
	{
		renderNode(pipelineData, child, instanceIndex, modelIndex, alphaMaskFilter, doubleSided);
	}
}

void MainApp::rasterizeGltf()
{
	const auto drawGltfWithPipeline = [&](PipelineData *pipelineData, AlphaMaskFilter alphaMaskFilter, bool doubleSided)
	{
		vkCmdBindPipeline(frameData.commandBuffers[currentFrame][0]->getHandle(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineData->pipeline->getHandle());

		uint64_t lastModelIndex{ 0ull };
		for (uint32_t index = 0u; index < gltfInstances.size(); index++)
		{
			GltfModelRenderingData &gltfModelRenderingData = gltfModelRenderingDataList[gltfInstances[index].modelIndex];
			vulkr::gltf::SceneAsset &model = gltfModelRenderingData.gltfModel;

			// Bind the vertex and index buffers if the instance model is different from the previous one (we always bind for the first one)
			if (index == 0 || gltfInstances[index].modelIndex != lastModelIndex)
			{
				VkBuffer vertexBuffers[] = { model.vertexBuffer->getHandle() };
				VkDeviceSize offsets[] = { 0ull };

				vkCmdBindVertexBuffers(frameData.commandBuffers[currentFrame][0]->getHandle(), 0, 1, vertexBuffers, offsets);
				if (model.indexBuffer->getHandle() != VK_NULL_HANDLE)
				{
					vkCmdBindIndexBuffer(frameData.commandBuffers[currentFrame][0]->getHandle(), model.indexBuffer->getHandle(), 0, VK_INDEX_TYPE_UINT32);
				}

				lastModelIndex = gltfInstances[index].modelIndex;
			}

			for (auto node : model.nodes)
			{
				renderNode(pipelineData, node, index, gltfInstances[index].modelIndex, alphaMaskFilter, doubleSided);
			}
		}
	};

	if (activeRenderingTechnique == RenderingTechnique::FORWARD)
	{
		drawGltfWithPipeline(&pipelines.pbr, AlphaMaskFilter::ALL, false);
		drawGltfWithPipeline(&pipelines.pbrDoubleSided, AlphaMaskFilter::ALL, true);
	}
	else if (activeRenderingTechnique == RenderingTechnique::DEFERRED)
	{
		// Opaque geometry first so the alpha-masked pass keeps early depth testing, then the masked primitives
		drawGltfWithPipeline(&pipelines.mrtGeometryBuffer, AlphaMaskFilter::OPAQUE_ONLY, false);
		drawGltfWithPipeline(&pipelines.mrtGeometryBufferDoubleSided, AlphaMaskFilter::OPAQUE_ONLY, true);
		drawGltfWithPipeline(&pipelines.mrtGeometryBufferAlphaTest, AlphaMaskFilter::MASKED_ONLY, false);
		drawGltfWithPipeline(&pipelines.mrtGeometryBufferAlphaTestDoubleSided, AlphaMaskFilter::MASKED_ONLY, true);
	}
	else
	{
		LOGEANDABORT("rasterizeGltf has been called when the renderingTechnique is neither forward render or deferred rendering. This should not happen...")
	}
}

void MainApp::initiateDeferredShadingPass()
{
	PipelineData *pipelineData = &pipelines.deferredShading;
	vkCmdBindPipeline(frameData.commandBuffers[currentFrame][3]->getHandle(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineData->pipeline->getHandle());

	deferredShadingPushConstants.cameraPos = cameraController->getCamera()->getPosition();
	deferredShadingPushConstants.lightCount = static_cast<int>(sceneLights.size());
	vkCmdPushConstants(frameData.commandBuffers[currentFrame][3]->getHandle(), pipelineData->pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(DeferredShadingPushConstants), &deferredShadingPushConstants);

	std::vector<VkDescriptorSet> descriptorSets =
	{
		globalDescriptorSet->getHandle(),
		geometryBufferDescriptorSet->getHandle(),
		allGltfMaterialSamplersDescriptorSet->getHandle(),
		gltfMaterialDescriptorSet->getHandle()
	};
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][3]->getHandle(), pipelineData->pipeline->getBindPoint(), pipelineData->pipelineState->getPipelineLayout().getHandle(), 0, static_cast<uint32_t>(descriptorSets.size()), descriptorSets.data(), 0, NULL);

	// Draw full screen quad and process geometry buffer in fragment shader
	vkCmdDraw(frameData.commandBuffers[currentFrame][3]->getHandle(), 3, 1, 0, 0);
}

void MainApp::initializeBufferData()
{
	// Update the camera buffer
	CameraData cameraData{};
	cameraData.view = cameraController->getCamera()->getView();
	cameraData.proj = cameraController->getCamera()->getProjection();

	cameraBuffer->update(&cameraData, sizeof(CameraData));

	// Update the light buffer
	lightBuffer->update(sceneLights.data(), sizeof(LightData) * sceneLights.size());

	// Update the obj instance buffer
	void *mappedData = objInstanceBuffer->map();
	ObjInstance *objInstanceSSBO = static_cast<ObjInstance *>(mappedData);
	for (int instanceIndex = 0; instanceIndex < objInstances.size(); instanceIndex++)
	{
		objInstanceSSBO[instanceIndex].transform = objInstances[instanceIndex].transform;
		objInstanceSSBO[instanceIndex].transformIT = objInstances[instanceIndex].transformIT;
		objInstanceSSBO[instanceIndex].objIndex = objInstances[instanceIndex].objIndex;
		objInstanceSSBO[instanceIndex].textureOffset = objInstances[instanceIndex].textureOffset;
		objInstanceSSBO[instanceIndex].vertices = objInstances[instanceIndex].vertices;
		objInstanceSSBO[instanceIndex].indices = objInstances[instanceIndex].indices;
		objInstanceSSBO[instanceIndex].materials = objInstances[instanceIndex].materials;
		objInstanceSSBO[instanceIndex].materialIndices = objInstances[instanceIndex].materialIndices;
	}
	objInstanceBuffer->unmap();
	objInstanceBuffer->flush();

	// Update the gltf instance buffer
	mappedData = gltfInstanceBuffer->map();
	GltfInstance *gtlfInstanceSSBO = static_cast<GltfInstance *>(mappedData);
	for (int instanceIndex = 0; instanceIndex < gltfInstances.size(); instanceIndex++)
	{
		gtlfInstanceSSBO[instanceIndex].transform = gltfInstances[instanceIndex].transform;
		gtlfInstanceSSBO[instanceIndex].modelIndex = gltfInstances[instanceIndex].modelIndex;
	}
	gltfInstanceBuffer->unmap();
	gltfInstanceBuffer->flush();
}

void MainApp::updateGltfAnimations(float deltaTime)
{
	for (GltfModelRenderingData &modelData : gltfModelRenderingDataList)
	{
		std::vector<gltf::Animation> &animations = modelData.gltfModel.animations;
		if (animations.empty())
		{
			continue;
		}

		if (modelData.activeAnimationIndex >= animations.size())
		{
			modelData.activeAnimationIndex = 0;
		}

		const gltf::Animation &animation = animations[modelData.activeAnimationIndex];
		if (animation.start > animation.end)
		{
			continue;
		}

		const float duration = animation.end - animation.start;
		if (duration > 0.0f)
		{
			modelData.animationTime = std::fmod(modelData.animationTime + deltaTime, duration);
			modelData.gltfModel.updateAnimation(modelData.activeAnimationIndex, animation.start + modelData.animationTime);
		}
		else
		{
			modelData.gltfModel.updateAnimation(modelData.activeAnimationIndex, animation.start);
		}
	}
}

void MainApp::dataUpdatePerFrame()
{
	bool hasCameraUpdated = cameraController->getCamera()->isUpdated();
	cameraController->getCamera()->resetUpdatedFlag();

	if (hasCameraUpdated)
	{
		// Update the camera buffer
		CameraData cameraData{};
		cameraData.view = cameraController->getCamera()->getView();
		cameraData.proj = cameraController->getCamera()->getProjection();

		cameraBuffer->update(&cameraData, sizeof(CameraData));
	}

	if (haveLightsUpdated)
	{
		// Update the light buffer
		lightBuffer->update(sceneLights.data(), sizeof(LightData) * sceneLights.size());

		haveLightsUpdated = false;
	}

	// TAA bookkeeping; the frame counter drives both the jitter sequence and the history blend weight
	const bool taaActive = temporalAntiAliasingEnabled && activeRenderingTechnique == RenderingTechnique::FORWARD;
	if (taaActive)
	{
		// Geometry revealed by a camera move cannot be reprojected out of the history, so start over for a frame
		if (hasCameraUpdated)
		{
			resetFrameSinceViewChange();
		}
		taaPushConstants.frameSinceViewChange += 1;
		raytracingPushConstants.frameSinceViewChange += 1; // TODO remove; unused
	}
	else
	{
		taaPushConstants.frameSinceViewChange = 0;
		taaPushConstants.jitter = glm::vec2(0.0f);
		raytracingPushConstants.frameSinceViewChange = 0; // TODO remove; unused
	}
}

// TODO: as opposed to doing slot based binding of descriptor sets which leads to multiple vkCmdBindDescriptorSets calls per drawcall, you can use
// frequency based descriptor sets and use dynamicOffsetCount: see https://zeux.io/2020/02/27/writing-an-efficient-vulkan-renderer/, or just bindless decriptors altogether
void MainApp::rasterizeObj()
{
	debugUtilBeginLabel(frameData.commandBuffers[currentFrame][0]->getHandle(), "Rasterize");

	PipelineData &pipelineData = pipelines.offscreen;

	// Bind the pipeline
	vkCmdBindPipeline(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData.pipeline->getBindPoint(), pipelineData.pipeline->getHandle());

	// Global data descriptor
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 0u, 1u, &globalDescriptorSet->getHandle(), 0u, nullptr);

	// Object data descriptor
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 1u, 1u, &objectDescriptorSet->getHandle(), 0u, nullptr);

	// Texture descriptor
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 2u, 1u, &textureDescriptorSet->getHandle(), 0u, nullptr);

	// Taa data descriptor
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 3u, 1u, &taaDescriptorSet->getHandle(), 0u, nullptr);

	// Push constants
	vkCmdPushConstants(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData.pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_VERTEX_BIT, 0u, sizeof(TaaPushConstants), &taaPushConstants);
	vkCmdPushConstants(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData.pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(TaaPushConstants), sizeof(RasterizationPushConstants), &rasterizationPushConstants);

	// Bind vertices, indices and call the draw method
	uint64_t lastObjIndex{ 0ull };
	for (uint32_t index = 0u; index < objInstances.size(); index++)
	{
		ObjModelRenderingData &objModelRenderingData = objModelRenderingDataList[objInstances[index].objIndex];
		// Bind the vertex and index buffers if the instance model is different from the previous one (we always bind for the first one)
		if (index == 0 || objInstances[index].objIndex != lastObjIndex)
		{
			VkBuffer vertexBuffers[] = { objModelRenderingData.vertexBuffer->getHandle() };
			VkDeviceSize offsets[] = { 0ull };
			vkCmdBindVertexBuffers(frameData.commandBuffers[currentFrame][0]->getHandle(), 0u, 1u, vertexBuffers, offsets);
			vkCmdBindIndexBuffer(frameData.commandBuffers[currentFrame][0]->getHandle(), objModelRenderingData.indexBuffer->getHandle(), 0ull, VK_INDEX_TYPE_UINT32);

			lastObjIndex = objInstances[index].objIndex;
		}

		vkCmdDrawIndexed(frameData.commandBuffers[currentFrame][0]->getHandle(), to_u32(objModelRenderingData.indicesCount), 1u, 0u, 0, index);
	}

	debugUtilEndLabel(frameData.commandBuffers[currentFrame][0]->getHandle());
}

void MainApp::rasterizeObjDeferred()
{
	debugUtilBeginLabel(frameData.commandBuffers[currentFrame][0]->getHandle(), "Rasterize OBJ G-buffer");

	PipelineData &pipelineData = pipelines.mrtGeometryBufferObj;
	const VkCommandBuffer commandBuffer = frameData.commandBuffers[currentFrame][0]->getHandle();

	vkCmdBindPipeline(commandBuffer, pipelineData.pipeline->getBindPoint(), pipelineData.pipeline->getHandle());

	// Global data (camera) and object data (per-instance transforms and material buffer addresses)
	vkCmdBindDescriptorSets(commandBuffer, pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 0u, 1u, &globalDescriptorSet->getHandle(), 0u, nullptr);
	vkCmdBindDescriptorSets(commandBuffer, pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 1u, 1u, &objectDescriptorSet->getHandle(), 0u, nullptr);

	uint64_t lastObjIndex{ 0ull };
	for (uint32_t index = 0u; index < objInstances.size(); index++)
	{
		ObjModelRenderingData &objModelRenderingData = objModelRenderingDataList[objInstances[index].objIndex];
		// Bind the vertex and index buffers and the model's material range if the instance model is different from the previous one
		if (index == 0u || objInstances[index].objIndex != lastObjIndex)
		{
			VkBuffer vertexBuffers[] = { objModelRenderingData.vertexBuffer->getHandle() };
			VkDeviceSize offsets[] = { 0ull };
			vkCmdBindVertexBuffers(commandBuffer, 0u, 1u, vertexBuffers, offsets);
			vkCmdBindIndexBuffer(commandBuffer, objModelRenderingData.indexBuffer->getHandle(), 0ull, VK_INDEX_TYPE_UINT32);

			mrtGeometryBufferObjPushConstants.materialOffset = static_cast<int>(objModelRenderingData.materialBufferOffset);
			vkCmdPushConstants(commandBuffer, pipelineData.pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(MrtGeometryBufferObjPushConstants), &mrtGeometryBufferObjPushConstants);

			lastObjIndex = objInstances[index].objIndex;
		}

		vkCmdDrawIndexed(commandBuffer, to_u32(objModelRenderingData.indicesCount), 1u, 0u, 0, index);
	}

	debugUtilEndLabel(commandBuffer);
}

void MainApp::postProcess()
{
	debugUtilBeginLabel(frameData.commandBuffers[currentFrame][1]->getHandle(), "Temporal Anti-Aliasing Resolve");

	PipelineData &pipelineData = pipelines.postProcess;

	// Bind the pipeline
	vkCmdBindPipeline(frameData.commandBuffers[currentFrame][1]->getHandle(), pipelineData.pipeline->getBindPoint(), pipelineData.pipeline->getHandle());

	// History, velocity and scene color images
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][1]->getHandle(), pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 0, 1, &postProcessingDescriptorSet->getHandle(), 0, nullptr);

	// Push constants (image extent, jitter for this frame and the history frame, and the history weight)
	vkCmdPushConstants(frameData.commandBuffers[currentFrame][1]->getHandle(), pipelineData.pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PostProcessPushConstants), &postProcessPushConstants);

	// Fullscreen triangle; every pixel of the render target is resolved
	vkCmdDraw(frameData.commandBuffers[currentFrame][1]->getHandle(), 3u, 1u, 0u, 0u);

	debugUtilEndLabel(frameData.commandBuffers[currentFrame][1]->getHandle());
}

void MainApp::setupTimer()
{
	drawingTimer = std::make_unique<Timer>();
	drawingTimer->start();
}

float createHaltonSequence(uint32_t index, uint32_t base)
{
	float f = 1.0f;
	float r = 0.0f;
	uint32_t current = index;
	do
	{
		f = f / base;
		r = r + f * (current % base);
		current = static_cast<uint32_t>(glm::floor(current / base));
	} while (current > 0);
	return r;
}

void MainApp::initializeHaltonSequenceArray()
{
	// Centered samples in the [-0.5, 0.5] pixel range; a TAA jitter of a full pixel or more only blurs the image
	for (int i = 0; i < taaDepth; ++i)
	{
		haltonSequence[i] = glm::vec2(createHaltonSequence(i + 1, 2), createHaltonSequence(i + 1, 3)) - glm::vec2(0.5f);
	}
}

void MainApp::createInstance()
{
	m_instance = std::make_unique<Instance>(getName());
	g_instanceHandle = m_instance->getHandle();
}

void MainApp::createSurface()
{
	platform.createSurface(m_instance->getHandle());
	m_surface = platform.getSurface();
}

void MainApp::createDevice()
{
	std::unique_ptr<PhysicalDevice> physicalDevice = m_instance->getSuitablePhysicalDevice();

	m_workGroupSize = std::min(64u, physicalDevice->getProperties().limits.maxComputeWorkGroupSize[0]);
	m_shadedMemorySize = std::min(1024u, physicalDevice->getProperties().limits.maxComputeSharedMemorySize);

	device = std::make_unique<Device>(std::move(physicalDevice), m_surface, deviceExtensions);
}

void MainApp::createSwapchain()
{
	const std::set<VkImageUsageFlagBits> imageUsageFlags{ VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT };
	swapchain = std::make_unique<Swapchain>(*device, m_surface, VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR, VK_PRESENT_MODE_FIFO_KHR, imageUsageFlags, m_graphicsQueue->getFamilyIndex(), m_presentQueue->getFamilyIndex());

	postProcessPushConstants.imageExtent = glm::vec2(swapchain->getProperties().imageExtent.width, swapchain->getProperties().imageExtent.height);
}

void MainApp::setupCamera()
{
	cameraController = std::make_unique<CameraController>(swapchain->getProperties().imageExtent.width, swapchain->getProperties().imageExtent.height);
	cameraController->getCamera()->setPerspectiveProjection(45.0f, swapchain->getProperties().imageExtent.width / (float)swapchain->getProperties().imageExtent.height, 0.1f, 500.0f);
	cameraController->getCamera()->setView(glm::vec3(6.0f, 2.5f, 12.0f), glm::vec3(1.25f, 1.0f, 8.0f), glm::vec3(0.0f, 1.0f, 0.0f));
}

void MainApp::createMainRenderPass()
{
	std::vector<Attachment> attachments;
	Attachment outputImageAttachment{}; // outputImage
	outputImageAttachment.format = outputImageView->getFormat();
	outputImageAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
	outputImageAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	outputImageAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	outputImageAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	outputImageAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	outputImageAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	// The post processing pass samples this image, so it has to stay in the general layout for both the
	// rasterization and raytracing paths instead of the optimal color attachment layout.
	outputImageAttachment.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
	attachments.push_back(outputImageAttachment);

	VkAttachmentReference2 outputImageAttachmentRef{ VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2 };
	outputImageAttachmentRef.pNext = nullptr;
	outputImageAttachmentRef.attachment = 0u;
	outputImageAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	outputImageAttachmentRef.aspectMask = 0u;
	mainRenderPass.colorAttachments.push_back(outputImageAttachmentRef);

	Attachment velocityImageAttachment{}; // velocityImage
	velocityImageAttachment.format = velocityImageView->getFormat();
	velocityImageAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
	velocityImageAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	velocityImageAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	velocityImageAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	velocityImageAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	velocityImageAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	velocityImageAttachment.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
	attachments.push_back(velocityImageAttachment);

	VkAttachmentReference2 velocityImageAttachmentRef{ VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2 };
	velocityImageAttachmentRef.pNext = nullptr;
	velocityImageAttachmentRef.attachment = 1u;
	velocityImageAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	velocityImageAttachmentRef.aspectMask = 0u;
	mainRenderPass.colorAttachments.push_back(velocityImageAttachmentRef);

	Attachment depthAttachment{};
	depthAttachment.format = getSupportedDepthFormat(device->getPhysicalDevice().getHandle());
	depthAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
	depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	depthAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	depthAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	depthAttachment.initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	depthAttachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	attachments.push_back(depthAttachment);

	VkAttachmentReference2 depthAttachmentRef{ VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2 };
	depthAttachmentRef.pNext = nullptr;
	depthAttachmentRef.attachment = 2u;
	depthAttachmentRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	depthAttachmentRef.aspectMask = 0u;
	mainRenderPass.depthStencilAttachments.push_back(depthAttachmentRef);

	mainRenderPass.subpasses.emplace_back(
		mainRenderPass.inputAttachments,
		mainRenderPass.colorAttachments,
		mainRenderPass.resolveAttachments,
		mainRenderPass.depthStencilAttachments,
		mainRenderPass.preserveAttachments,
		VK_PIPELINE_BIND_POINT_GRAPHICS
	);

	std::vector<VkSubpassDependency2> dependencies;
	dependencies.resize(2);

	VkMemoryBarrier2 memoryBarrierForFirstSubpassDependency = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR,
		.pNext = nullptr,
		.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
		.srcAccessMask = VK_ACCESS_2_NONE, // We don't have anything that we need to flush
		.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
		.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
	};
	dependencies[0].sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
	dependencies[0].pNext = &memoryBarrierForFirstSubpassDependency;
	dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
	dependencies[0].dstSubpass = 0u; // References the subpass index in the subpasses array
	// srcStageMask, dstStageMask, srcAccessMask and dstAccessMask on subpassDependency2 are ignored since we're passing in a memory barrier
	dependencies[0].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

	VkMemoryBarrier2 memoryBarrierForLastSubpassDependency = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR,
		.pNext = nullptr,
		.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
		.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
		.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT
	};
	dependencies[1].sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
	dependencies[1].pNext = &memoryBarrierForLastSubpassDependency;
	dependencies[1].srcSubpass = 0u;
	dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
	// srcStageMask, dstStageMask, srcAccessMask and dstAccessMask on subpassDependency2 are ignored since we're passing in a memory barrier
	dependencies[1].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

	mainRenderPass.renderPass = std::make_unique<RenderPass>(*device, attachments, mainRenderPass.subpasses, dependencies);
	setDebugUtilsObjectName(device->getHandle(), mainRenderPass.renderPass->getHandle(), "mainRenderPass");
}

void MainApp::createPostRenderPass()
{
	// The TAA resolve pass draws a fullscreen triangle into the post process image. It has no depth or vertex
	// input, and every pixel is written (the resolve either blends in the history or copies the scene color
	// through), so the previous contents of the attachment do not need to be loaded.
	std::vector<Attachment> attachments;
	Attachment colorAttachment{}; // postProcessImage
	colorAttachment.format = swapchain->getProperties().surfaceFormat.format;
	colorAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
	colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	colorAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	colorAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	colorAttachment.initialLayout = VK_IMAGE_LAYOUT_GENERAL;
	colorAttachment.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
	attachments.push_back(colorAttachment);

	VkAttachmentReference2 colorAttachmentRef{ VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2 };
	colorAttachmentRef.pNext = nullptr;
	colorAttachmentRef.attachment = 0u;
	colorAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	colorAttachmentRef.aspectMask = 0u;
	postRenderPass.colorAttachments.push_back(colorAttachmentRef);

	postRenderPass.subpasses.emplace_back(
		postRenderPass.inputAttachments,
		postRenderPass.colorAttachments,
		postRenderPass.resolveAttachments,
		postRenderPass.depthStencilAttachments,
		postRenderPass.preserveAttachments,
		VK_PIPELINE_BIND_POINT_GRAPHICS
	);

	std::vector<VkSubpassDependency2> dependencies;
	dependencies.resize(2);

	VkMemoryBarrier2 memoryBarrierForFirstSubpassDependency = {
	.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR,
	.pNext = nullptr,
	// The previous frame's history snapshot read this attachment, so that read has to complete before the pass
	// starts writing it again; the fragment shader's own reads of the history/velocity/scene color images are
	// ordered by the semaphore and the explicit barrier in the command buffer
	.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
	.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT,
	.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
	// Matches the UI pass dependencies exactly: the two render passes share one framebuffer, and a framebuffer is
	// only compatible with render passes whose subpass dependencies agree on their stage and access masks
	.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
	};
	dependencies[0].sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
	dependencies[0].pNext = &memoryBarrierForFirstSubpassDependency;
	dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
	dependencies[0].dstSubpass = 0u; // References the subpass index in the subpasses array
	// srcStageMask, dstStageMask, srcAccessMask and dstAccessMask on subpassDependency2 are ignored since we're passing in a memory barrier
	dependencies[0].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

	VkMemoryBarrier2 memoryBarrierForLastSubpassDependency = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR,
		.pNext = nullptr,
		.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
		.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
		.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT
	};
	dependencies[1].sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
	dependencies[1].pNext = &memoryBarrierForLastSubpassDependency;
	dependencies[1].srcSubpass = 0u;
	dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
	// srcStageMask, dstStageMask, srcAccessMask and dstAccessMask on subpassDependency2 are ignored since we're passing in a memory barrier
	dependencies[1].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

	postRenderPass.renderPass = std::make_unique<RenderPass>(*device, attachments, postRenderPass.subpasses, dependencies);
	setDebugUtilsObjectName(device->getHandle(), postRenderPass.renderPass->getHandle(), "postProcessRenderPass");
}

void MainApp::createPostProcessUiRenderPass()
{
	// ImGui is composited on top of the resolved image in a separate pass so that the TAA history (which is
	// copied before this pass runs) never contains UI pixels.
	std::vector<Attachment> attachments;
	Attachment colorAttachment{};
	colorAttachment.format = swapchain->getProperties().surfaceFormat.format;
	colorAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
	colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
	colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	colorAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	colorAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	colorAttachment.initialLayout = VK_IMAGE_LAYOUT_GENERAL;
	colorAttachment.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
	attachments.push_back(colorAttachment);

	VkAttachmentReference2 colorAttachmentRef{ VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2 };
	colorAttachmentRef.pNext = nullptr;
	colorAttachmentRef.attachment = 0u;
	colorAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	colorAttachmentRef.aspectMask = 0u;
	postProcessUiRenderPass.colorAttachments.push_back(colorAttachmentRef);

	postProcessUiRenderPass.subpasses.emplace_back(
		postProcessUiRenderPass.inputAttachments,
		postProcessUiRenderPass.colorAttachments,
		postProcessUiRenderPass.resolveAttachments,
		postProcessUiRenderPass.depthStencilAttachments,
		postProcessUiRenderPass.preserveAttachments,
		VK_PIPELINE_BIND_POINT_GRAPHICS
	);

	std::vector<VkSubpassDependency2> dependencies;
	dependencies.resize(2);

	VkMemoryBarrier2 memoryBarrierForFirstSubpassDependency = {
	.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR,
	.pNext = nullptr,
	// The resolve pass wrote the attachment and the history copy read it; both have to be ordered before this
	// pass loads the resolved image and blends the UI over it
	.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
	.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT,
	.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
	.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
	};
	dependencies[0].sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
	dependencies[0].pNext = &memoryBarrierForFirstSubpassDependency;
	dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
	dependencies[0].dstSubpass = 0u;
	dependencies[0].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

	VkMemoryBarrier2 memoryBarrierForLastSubpassDependency = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR,
		.pNext = nullptr,
		.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
		.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
		.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT
	};
	dependencies[1].sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
	dependencies[1].pNext = &memoryBarrierForLastSubpassDependency;
	dependencies[1].srcSubpass = 0u;
	dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
	dependencies[1].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

	postProcessUiRenderPass.renderPass = std::make_unique<RenderPass>(*device, attachments, postProcessUiRenderPass.subpasses, dependencies);
	setDebugUtilsObjectName(device->getHandle(), postProcessUiRenderPass.renderPass->getHandle(), "postProcessUiRenderPass");
}

void MainApp::createMrtGeometryBufferRenderPass()
{
	std::vector<Attachment> attachments;
	Attachment positionImageAttachment{}; // positionImage
	positionImageAttachment.format = positionImageView->getFormat();
	positionImageAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
	positionImageAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	positionImageAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	positionImageAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	positionImageAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	positionImageAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	positionImageAttachment.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	attachments.push_back(positionImageAttachment);

	VkAttachmentReference2 positionImageAttachmentRef{ VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2 };
	positionImageAttachmentRef.pNext = nullptr;
	positionImageAttachmentRef.attachment = 0u;
	positionImageAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	positionImageAttachmentRef.aspectMask = 0u;
	mrtGeometryBufferRenderPass.colorAttachments.push_back(positionImageAttachmentRef);

	Attachment normalImageAttachment{}; // normalImage
	normalImageAttachment.format = normalImageView->getFormat();
	normalImageAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
	normalImageAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	normalImageAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	normalImageAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	normalImageAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	normalImageAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	normalImageAttachment.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	attachments.push_back(normalImageAttachment);

	VkAttachmentReference2 normalImageAttachmentRef{ VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2 };
	normalImageAttachmentRef.pNext = nullptr;
	normalImageAttachmentRef.attachment = 1u;
	normalImageAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	normalImageAttachmentRef.aspectMask = 0u;
	mrtGeometryBufferRenderPass.colorAttachments.push_back(normalImageAttachmentRef);

	Attachment uv0ImageAttachment{}; // uv0Image
	uv0ImageAttachment.format = uv0ImageView->getFormat();
	uv0ImageAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
	uv0ImageAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	uv0ImageAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	uv0ImageAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	uv0ImageAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	uv0ImageAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	uv0ImageAttachment.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	attachments.push_back(uv0ImageAttachment);

	VkAttachmentReference2 uv0ImageAttachmentRef{ VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2 };
	uv0ImageAttachmentRef.pNext = nullptr;
	uv0ImageAttachmentRef.attachment = 2u;
	uv0ImageAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	uv0ImageAttachmentRef.aspectMask = 0u;
	mrtGeometryBufferRenderPass.colorAttachments.push_back(uv0ImageAttachmentRef);

	Attachment uv1ImageAttachment{}; // uv1Image
	uv1ImageAttachment.format = uv1ImageView->getFormat();
	uv1ImageAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
	uv1ImageAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	uv1ImageAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	uv1ImageAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	uv1ImageAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	uv1ImageAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	uv1ImageAttachment.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	attachments.push_back(uv1ImageAttachment);

	VkAttachmentReference2 uv1ImageAttachmentRef{ VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2 };
	uv1ImageAttachmentRef.pNext = nullptr;
	uv1ImageAttachmentRef.attachment = 3u;
	uv1ImageAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	uv1ImageAttachmentRef.aspectMask = 0u;
	mrtGeometryBufferRenderPass.colorAttachments.push_back(uv1ImageAttachmentRef);

	Attachment color0ImageAttachment{}; // color0Image
	color0ImageAttachment.format = color0ImageView->getFormat();
	color0ImageAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
	color0ImageAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	color0ImageAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	color0ImageAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	color0ImageAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	color0ImageAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	color0ImageAttachment.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	attachments.push_back(color0ImageAttachment);

	VkAttachmentReference2 color0ImageAttachmentRef{ VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2 };
	color0ImageAttachmentRef.pNext = nullptr;
	color0ImageAttachmentRef.attachment = 4u;
	color0ImageAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	color0ImageAttachmentRef.aspectMask = 0u;
	mrtGeometryBufferRenderPass.colorAttachments.push_back(color0ImageAttachmentRef);

	Attachment materialIndexImageAttachment{}; // materialIndexImage
	materialIndexImageAttachment.format = materialIndexImageView->getFormat();
	materialIndexImageAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
	materialIndexImageAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	materialIndexImageAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	materialIndexImageAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	materialIndexImageAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	materialIndexImageAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	materialIndexImageAttachment.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	attachments.push_back(materialIndexImageAttachment);

	VkAttachmentReference2 materialIndexImageAttachmentRef{ VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2 };
	materialIndexImageAttachmentRef.pNext = nullptr;
	materialIndexImageAttachmentRef.attachment = 5u;
	materialIndexImageAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	materialIndexImageAttachmentRef.aspectMask = 0u;
	mrtGeometryBufferRenderPass.colorAttachments.push_back(materialIndexImageAttachmentRef);

	Attachment depthAttachment{};
	depthAttachment.format = getSupportedDepthFormat(device->getPhysicalDevice().getHandle());
	depthAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
	depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	depthAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	depthAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	depthAttachment.initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	depthAttachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	attachments.push_back(depthAttachment);

	VkAttachmentReference2 depthAttachmentRef{ VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2 };
	depthAttachmentRef.pNext = nullptr;
	depthAttachmentRef.attachment = 6u;
	depthAttachmentRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	depthAttachmentRef.aspectMask = 0u;
	mrtGeometryBufferRenderPass.depthStencilAttachments.push_back(depthAttachmentRef);

	mrtGeometryBufferRenderPass.subpasses.emplace_back(
		mrtGeometryBufferRenderPass.inputAttachments,
		mrtGeometryBufferRenderPass.colorAttachments,
		mrtGeometryBufferRenderPass.resolveAttachments,
		mrtGeometryBufferRenderPass.depthStencilAttachments,
		mrtGeometryBufferRenderPass.preserveAttachments,
		VK_PIPELINE_BIND_POINT_GRAPHICS
	);

	std::vector<VkSubpassDependency2> dependencies;
	dependencies.resize(2);

	VkMemoryBarrier2 memoryBarrierForFirstSubpassDependency =
	{
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR,
		.pNext = nullptr,
		.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
		.srcAccessMask = VK_ACCESS_2_NONE, // We don't have anything that we need to flush
		.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
		.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT
	};
	dependencies[0].sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
	dependencies[0].pNext = &memoryBarrierForFirstSubpassDependency;
	dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
	dependencies[0].dstSubpass = 0u; // References the subpass index in the subpasses array
	// srcStageMask, dstStageMask, srcAccessMask and dstAccessMask on subpassDependency2 are ignored since we're passing in a memory barrier
	dependencies[0].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

	VkMemoryBarrier2 memoryBarrierForLastSubpassDependency =
	{
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR,
		.pNext = nullptr,
		.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
		.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
		.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT
	};
	dependencies[1].sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
	dependencies[1].pNext = &memoryBarrierForLastSubpassDependency;
	dependencies[1].srcSubpass = 0u;
	dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
	// srcStageMask, dstStageMask, srcAccessMask and dstAccessMask on subpassDependency2 are ignored since we're passing in a memory barrier
	dependencies[1].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

	mrtGeometryBufferRenderPass.renderPass = std::make_unique<RenderPass>(*device, attachments, mrtGeometryBufferRenderPass.subpasses, dependencies);
	setDebugUtilsObjectName(device->getHandle(), mrtGeometryBufferRenderPass.renderPass->getHandle(), "mrtGeometryBufferRenderPass");
}

void MainApp::createDeferredShadingRenderPass()
{
	std::vector<Attachment> attachments;
	Attachment outputImageAttachment{}; // outputImage
	outputImageAttachment.format = outputImageView->getFormat();
	outputImageAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
	outputImageAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	outputImageAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	outputImageAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	outputImageAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	outputImageAttachment.initialLayout = VK_IMAGE_LAYOUT_GENERAL;
	outputImageAttachment.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
	attachments.push_back(outputImageAttachment);

	VkAttachmentReference2 colorAttachmentRef{ VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2 };
	colorAttachmentRef.pNext = nullptr;
	colorAttachmentRef.attachment = 0u;
	colorAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	colorAttachmentRef.aspectMask = 0u;
	deferredShadingRenderPass.colorAttachments.push_back(colorAttachmentRef);

	Attachment depthAttachment{};
	depthAttachment.format = getSupportedDepthFormat(device->getPhysicalDevice().getHandle());
	depthAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
	depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	depthAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	depthAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	depthAttachment.initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	depthAttachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	attachments.push_back(depthAttachment);

	VkAttachmentReference2 depthAttachmentRef{ VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2 };
	depthAttachmentRef.pNext = nullptr;
	depthAttachmentRef.attachment = 1u;
	depthAttachmentRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	depthAttachmentRef.aspectMask = 0u;
	deferredShadingRenderPass.depthStencilAttachments.push_back(depthAttachmentRef);

	deferredShadingRenderPass.subpasses.emplace_back(
		deferredShadingRenderPass.inputAttachments,
		deferredShadingRenderPass.colorAttachments,
		deferredShadingRenderPass.resolveAttachments,
		deferredShadingRenderPass.depthStencilAttachments,
		deferredShadingRenderPass.preserveAttachments,
		VK_PIPELINE_BIND_POINT_GRAPHICS
	);

	std::vector<VkSubpassDependency2> dependencies;
	dependencies.resize(2);

	VkMemoryBarrier2 memoryBarrierForFirstSubpassDependency =
	{
	.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR,
	.pNext = nullptr,
	.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
	.srcAccessMask = VK_ACCESS_2_NONE, // we don't have anything to flush
	.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
	.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT // The clear on depth counts as a write operation I believe so we need appropriate access masks
	};
	dependencies[0].sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
	dependencies[0].pNext = &memoryBarrierForFirstSubpassDependency;
	dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
	dependencies[0].dstSubpass = 0u; // References the subpass index in the subpasses array
	// srcStageMask, dstStageMask, srcAccessMask and dstAccessMask on subpassDependency2 are ignored since we're passing in a memory barrier
	dependencies[0].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

	VkMemoryBarrier2 memoryBarrierForLastSubpassDependency =
	{
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2_KHR,
		.pNext = nullptr,
		.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
		.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
		.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT
	};

	dependencies[1].sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
	dependencies[1].pNext = &memoryBarrierForLastSubpassDependency;
	dependencies[1].srcSubpass = 0u;
	dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
	// srcStageMask, dstStageMask, srcAccessMask and dstAccessMask on subpassDependency2 are ignored since we're passing in a memory barrier
	dependencies[1].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

	deferredShadingRenderPass.renderPass = std::make_unique<RenderPass>(*device, attachments, deferredShadingRenderPass.subpasses, dependencies);
	setDebugUtilsObjectName(device->getHandle(), deferredShadingRenderPass.renderPass->getHandle(), "deferredShadingRenderPass");
}


void MainApp::createDescriptorSetLayouts()
{
	// Global descriptor set layout
	VkDescriptorSetLayoutBinding cameraBufferLayoutBinding{};
	cameraBufferLayoutBinding.binding = 0u;
	cameraBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	cameraBufferLayoutBinding.descriptorCount = 1u;
	cameraBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR; // TODO: not used in fragment bit, closest hit shader
	cameraBufferLayoutBinding.pImmutableSamplers = nullptr; // Optional
	VkDescriptorSetLayoutBinding lightBufferLayoutBinding{};
	lightBufferLayoutBinding.binding = 1u;
	lightBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	lightBufferLayoutBinding.descriptorCount = 1u;
	lightBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR; // TODO not being used in vertex bit
	lightBufferLayoutBinding.pImmutableSamplers = nullptr; // Optional

	std::vector<VkDescriptorSetLayoutBinding> globalDescriptorSetLayoutBindings{ cameraBufferLayoutBinding, lightBufferLayoutBinding };
	globalDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, globalDescriptorSetLayoutBindings);

	// Object descriptor set layout
	VkDescriptorSetLayoutBinding objInstanceBufferLayoutBinding{};
	objInstanceBufferLayoutBinding.binding = 0u;
	objInstanceBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	objInstanceBufferLayoutBinding.descriptorCount = 1u;
	objInstanceBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_COMPUTE_BIT;
	objInstanceBufferLayoutBinding.pImmutableSamplers = nullptr;

	VkDescriptorSetLayoutBinding gltfInstanceBufferLayoutBinding{};
	gltfInstanceBufferLayoutBinding.binding = 1u;
	gltfInstanceBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	gltfInstanceBufferLayoutBinding.descriptorCount = 1u;
	gltfInstanceBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_COMPUTE_BIT;
	gltfInstanceBufferLayoutBinding.pImmutableSamplers = nullptr;

	std::vector<VkDescriptorSetLayoutBinding> objectDescriptorSetLayoutBindings{ objInstanceBufferLayoutBinding, gltfInstanceBufferLayoutBinding };
	objectDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, objectDescriptorSetLayoutBindings);

	// Post processing descriptor set layout: the TAA resolve samples the history, velocity and scene color images
	VkDescriptorSetLayoutBinding historyImageLayoutBindingForPost{};
	historyImageLayoutBindingForPost.binding = 0u;
	historyImageLayoutBindingForPost.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	historyImageLayoutBindingForPost.descriptorCount = 1u;
	historyImageLayoutBindingForPost.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	historyImageLayoutBindingForPost.pImmutableSamplers = nullptr;
	VkDescriptorSetLayoutBinding velocityImageLayoutBindingForPost{};
	velocityImageLayoutBindingForPost.binding = 1u;
	velocityImageLayoutBindingForPost.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	velocityImageLayoutBindingForPost.descriptorCount = 1u;
	velocityImageLayoutBindingForPost.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	velocityImageLayoutBindingForPost.pImmutableSamplers = nullptr;
	VkDescriptorSetLayoutBinding sceneColorImageLayoutBindingForPost{};
	sceneColorImageLayoutBindingForPost.binding = 2u;
	sceneColorImageLayoutBindingForPost.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	sceneColorImageLayoutBindingForPost.descriptorCount = 1u;
	sceneColorImageLayoutBindingForPost.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	sceneColorImageLayoutBindingForPost.pImmutableSamplers = nullptr;

	std::vector<VkDescriptorSetLayoutBinding> postProcessingDescriptorSetLayoutBindings{
		historyImageLayoutBindingForPost,
		velocityImageLayoutBindingForPost,
		sceneColorImageLayoutBindingForPost
	};
	postProcessingDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, postProcessingDescriptorSetLayoutBindings);

	// Taa descriptor set layout
	VkDescriptorSetLayoutBinding previousFrameCameraBufferLayoutBindingForTaa{};
	previousFrameCameraBufferLayoutBindingForTaa.binding = 0u;
	previousFrameCameraBufferLayoutBindingForTaa.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	previousFrameCameraBufferLayoutBindingForTaa.descriptorCount = 1u;
	previousFrameCameraBufferLayoutBindingForTaa.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
	previousFrameCameraBufferLayoutBindingForTaa.pImmutableSamplers = nullptr;
	VkDescriptorSetLayoutBinding previousFrameObjectBufferLayoutBindingForTaa{};
	previousFrameObjectBufferLayoutBindingForTaa.binding = 1u;
	previousFrameObjectBufferLayoutBindingForTaa.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	previousFrameObjectBufferLayoutBindingForTaa.descriptorCount = 1u;
	previousFrameObjectBufferLayoutBindingForTaa.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
	previousFrameObjectBufferLayoutBindingForTaa.pImmutableSamplers = nullptr;

	std::vector<VkDescriptorSetLayoutBinding> taaDescriptorSetLayoutBindings{
		previousFrameCameraBufferLayoutBindingForTaa,
		previousFrameObjectBufferLayoutBindingForTaa
	};
	taaDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, taaDescriptorSetLayoutBindings);

	// Texture descriptor set layout
	VkDescriptorSetLayoutBinding samplerLayoutBinding{};
	samplerLayoutBinding.binding = 0u;
	samplerLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	samplerLayoutBinding.descriptorCount = to_u32(textureImageViews.size());
	samplerLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
	samplerLayoutBinding.pImmutableSamplers = nullptr;

	std::vector<VkDescriptorSetLayoutBinding> textureDescriptorSetLayoutBindings{ samplerLayoutBinding };
	textureDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, textureDescriptorSetLayoutBindings);

	// Particle compute descriptor set layout
	VkDescriptorSetLayoutBinding particleBufferLayoutBinding{};
	particleBufferLayoutBinding.binding = 0u;
	particleBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	particleBufferLayoutBinding.descriptorCount = 1u;
	particleBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	particleBufferLayoutBinding.pImmutableSamplers = nullptr;

	std::vector<VkDescriptorSetLayoutBinding> particleComputeDescriptorSetLayoutBindings{ particleBufferLayoutBinding };
	particleComputeDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, particleComputeDescriptorSetLayoutBindings);

	// glTF material sampler descriptor set layout
	std::vector<VkDescriptorSetLayoutBinding> gltfMaterialSamplersLayoutBinding =
	{
		{ 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, nullptr },
		{ 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, nullptr },
		{ 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, nullptr },
		{ 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, nullptr },
		{ 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, nullptr },
	};
	gltfMaterialSamplersDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, gltfMaterialSamplersLayoutBinding);


	// all glTF material sampler descriptor set layout
	std::vector<VkDescriptorSetLayoutBinding> allGltfMaterialSamplersLayoutBinding =
	{
		{ 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, to_u32(allGltfMaterials.size()), VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR, nullptr},
		{ 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, to_u32(allGltfMaterials.size()), VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR, nullptr },
		{ 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, to_u32(allGltfMaterials.size()), VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR, nullptr },
		{ 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, to_u32(allGltfMaterials.size()), VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR, nullptr },
		{ 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, to_u32(allGltfMaterials.size()), VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR, nullptr },
	};
	allGltfMaterialSamplersDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, allGltfMaterialSamplersLayoutBinding);

	// glTF node descriptor set layout
	std::vector<VkDescriptorSetLayoutBinding> gltfNodeLayoutBinding =
	{
		{ 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr },
		{ 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr },
	};
	gltfNodeDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, gltfNodeLayoutBinding);

	// glTF material descriptor set layout
	std::vector<VkDescriptorSetLayoutBinding> gltfMaterialSetLayoutBindings = {
	{ 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR, nullptr },
	};
	gltfMaterialDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, gltfMaterialSetLayoutBindings);

	// Geometry Buffer Descriptor Set Layout
	VkDescriptorSetLayoutBinding positionBufferLayoutBinding{};
	positionBufferLayoutBinding.binding = 0u;
	positionBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	positionBufferLayoutBinding.descriptorCount = 1u;
	positionBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	positionBufferLayoutBinding.pImmutableSamplers = nullptr;
	VkDescriptorSetLayoutBinding normalBufferLayoutBinding{};
	normalBufferLayoutBinding.binding = 1u;
	normalBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	normalBufferLayoutBinding.descriptorCount = 1u;
	normalBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	normalBufferLayoutBinding.pImmutableSamplers = nullptr;
	VkDescriptorSetLayoutBinding uv0BufferLayoutBinding{};
	uv0BufferLayoutBinding.binding = 2u;
	uv0BufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	uv0BufferLayoutBinding.descriptorCount = 1u;
	uv0BufferLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	uv0BufferLayoutBinding.pImmutableSamplers = nullptr;
	VkDescriptorSetLayoutBinding uv1BufferLayoutBinding{};
	uv1BufferLayoutBinding.binding = 3u;
	uv1BufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	uv1BufferLayoutBinding.descriptorCount = 1u;
	uv1BufferLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	uv1BufferLayoutBinding.pImmutableSamplers = nullptr;
	VkDescriptorSetLayoutBinding color0BufferLayoutBinding{};
	color0BufferLayoutBinding.binding = 4u;
	color0BufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	color0BufferLayoutBinding.descriptorCount = 1u;
	color0BufferLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	color0BufferLayoutBinding.pImmutableSamplers = nullptr;
	VkDescriptorSetLayoutBinding materialIndexBufferLayoutBinding{};
	materialIndexBufferLayoutBinding.binding = 5u;
	materialIndexBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	materialIndexBufferLayoutBinding.descriptorCount = 1u;
	materialIndexBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	materialIndexBufferLayoutBinding.pImmutableSamplers = nullptr;

	std::vector<VkDescriptorSetLayoutBinding> geometryBufferDescriptorSetLayoutBindings{
		positionBufferLayoutBinding,
		normalBufferLayoutBinding,
		uv0BufferLayoutBinding,
		uv1BufferLayoutBinding,
		color0BufferLayoutBinding,
		materialIndexBufferLayoutBinding
	};
	geometryBufferDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, geometryBufferDescriptorSetLayoutBindings);
}

void MainApp::createMainRasterizationPipeline()
{
	VertexInputState vertexInputState{};
	vertexInputState.bindingDescriptions.reserve(1);
	vertexInputState.attributeDescriptions.reserve(4);

	VkVertexInputBindingDescription bindingDescription{};
	bindingDescription.binding = 0;
	bindingDescription.stride = sizeof(VertexObj);
	bindingDescription.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
	vertexInputState.bindingDescriptions.emplace_back(bindingDescription);

	// Position at location 0
	VkVertexInputAttributeDescription positionAttributeDescription;
	positionAttributeDescription.location = 0;
	positionAttributeDescription.binding = 0;
	positionAttributeDescription.format = VK_FORMAT_R32G32B32_SFLOAT;
	positionAttributeDescription.offset = offsetof(VertexObj, position);
	// Normal at location 1
	VkVertexInputAttributeDescription normalAttributeDescription;
	normalAttributeDescription.location = 1;
	normalAttributeDescription.binding = 0;
	normalAttributeDescription.format = VK_FORMAT_R32G32B32_SFLOAT;
	normalAttributeDescription.offset = offsetof(VertexObj, normal);
	// Color at location 2
	VkVertexInputAttributeDescription colorAttributeDescription;
	colorAttributeDescription.location = 2;
	colorAttributeDescription.binding = 0;
	colorAttributeDescription.format = VK_FORMAT_R32G32B32_SFLOAT;
	colorAttributeDescription.offset = offsetof(VertexObj, color);
	// TexCoord at location 3
	VkVertexInputAttributeDescription textureCoordinateAttributeDescription;
	textureCoordinateAttributeDescription.location = 3;
	textureCoordinateAttributeDescription.binding = 0;
	textureCoordinateAttributeDescription.format = VK_FORMAT_R32G32_SFLOAT;
	textureCoordinateAttributeDescription.offset = offsetof(VertexObj, textureCoordinate);

	vertexInputState.attributeDescriptions.emplace_back(positionAttributeDescription);
	vertexInputState.attributeDescriptions.emplace_back(normalAttributeDescription);
	vertexInputState.attributeDescriptions.emplace_back(colorAttributeDescription);
	vertexInputState.attributeDescriptions.emplace_back(textureCoordinateAttributeDescription);

	InputAssemblyState inputAssemblyState{};
	inputAssemblyState.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	inputAssemblyState.primitiveRestartEnable = VK_FALSE;

	ViewportState viewportState{};
	VkViewport viewport{ 0.0f, 0.0f, static_cast<float>(swapchain->getProperties().imageExtent.width), static_cast<float>(swapchain->getProperties().imageExtent.height), 0.0f, 1.0f };
	viewportState.viewports.emplace_back(viewport);
	VkRect2D scissor{};
	scissor.offset = { 0, 0 };
	scissor.extent = swapchain->getProperties().imageExtent;
	viewportState.scissors.emplace_back(scissor);

	RasterizationState rasterizationState{};
	rasterizationState.depthClampEnable = VK_FALSE;
	rasterizationState.rasterizerDiscardEnable = VK_FALSE;
	rasterizationState.polygonMode = VK_POLYGON_MODE_FILL;
	rasterizationState.cullMode = VK_CULL_MODE_BACK_BIT;
	rasterizationState.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	rasterizationState.lineWidth = 1.0f;
	rasterizationState.depthBiasEnable = VK_FALSE;

	MultisampleState multisampleState{};
	multisampleState.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	multisampleState.sampleShadingEnable = VK_FALSE;

	DepthStencilState depthStencilState{};
	depthStencilState.depthTestEnable = VK_TRUE;
	depthStencilState.depthWriteEnable = VK_TRUE;
	// TODO: change this to VK_COMPARE_OP_GREATER: https://developer.nvidia.com/content/depth-precision-visualized , will need to also change the depthStencil clearValue to 0.0f instead of 1.0f
	depthStencilState.depthCompareOp = VK_COMPARE_OP_LESS;
	depthStencilState.depthBoundsTestEnable = VK_FALSE;
	depthStencilState.stencilTestEnable = VK_FALSE;

	ColorBlendAttachmentState colorBlendAttachmentState{};
	colorBlendAttachmentState.blendEnable = VK_FALSE;

	ColorBlendState colorBlendState{};
	colorBlendState.logicOpEnable = VK_FALSE;
	colorBlendState.logicOp = VK_LOGIC_OP_COPY;
	colorBlendState.attachments.emplace_back(colorBlendAttachmentState); // No blending for output image
	colorBlendState.attachments.emplace_back(colorBlendAttachmentState); // No blending for velocity image
	colorBlendState.blendConstants[0] = 0.0f;
	colorBlendState.blendConstants[1] = 0.0f;
	colorBlendState.blendConstants[2] = 0.0f;
	colorBlendState.blendConstants[3] = 0.0f;

	std::vector<VkDynamicState> dynamicStates;

	std::shared_ptr<ShaderSource> mainVertexShader = std::make_shared<ShaderSource>("forward_rendering/forward_obj.vert.spv");
	VkSpecializationInfo mainVertexShaderSpecializationInfo;
	mainVertexShaderSpecializationInfo.mapEntryCount = 0;
	mainVertexShaderSpecializationInfo.dataSize = 0;

	std::shared_ptr<ShaderSource> mainFragmentShader = std::make_shared<ShaderSource>("forward_rendering/forward_obj.frag.spv");
	struct SpecializationData
	{
		uint32_t maxLightCount;
	} specializationData;
	const std::array<VkSpecializationMapEntry, 1> entries{
		{
			{ 0u, offsetof(SpecializationData, maxLightCount), sizeof(uint32_t) }
		}
	};
	specializationData.maxLightCount = maxLightCount;

	VkSpecializationInfo mainFragmentShaderSpecializationInfo =
	{
		to_u32(entries.size()),
		entries.data(),
		to_u32(sizeof(SpecializationData)),
		&specializationData
	};

	std::vector<ShaderModule> shaderModules;
	shaderModules.emplace_back(*device, VK_SHADER_STAGE_VERTEX_BIT, mainVertexShaderSpecializationInfo, mainVertexShader);
	shaderModules.emplace_back(*device, VK_SHADER_STAGE_FRAGMENT_BIT, mainFragmentShaderSpecializationInfo, mainFragmentShader);

	std::vector<VkDescriptorSetLayout> descriptorSetLayoutHandles{
		globalDescriptorSetLayout->getHandle(),
		objectDescriptorSetLayout->getHandle(),
		textureDescriptorSetLayout->getHandle(),
		taaDescriptorSetLayout->getHandle()
	};

	std::vector<VkPushConstantRange> pushConstantRangeHandles;
	VkPushConstantRange taaPushConstantRange{ VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(TaaPushConstants) };
	pushConstantRangeHandles.push_back(taaPushConstantRange);
	VkPushConstantRange rasterizationPushConstantRange{ VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(TaaPushConstants), sizeof(RasterizationPushConstants) };
	pushConstantRangeHandles.push_back(rasterizationPushConstantRange);

	std::unique_ptr<GraphicsPipelineState> mainRasterizationPipelineState = std::make_unique<GraphicsPipelineState>(
		std::make_unique<PipelineLayout>(*device, shaderModules, descriptorSetLayoutHandles, pushConstantRangeHandles),
		*mainRenderPass.renderPass,
		vertexInputState,
		inputAssemblyState,
		viewportState,
		rasterizationState,
		multisampleState,
		depthStencilState,
		colorBlendState,
		dynamicStates
	);
	std::unique_ptr<GraphicsPipeline> mainRasterizationPipeline = std::make_unique<GraphicsPipeline>(*device, *mainRasterizationPipelineState, nullptr);

	pipelines.offscreen.pipelineState = std::move(mainRasterizationPipelineState);
	pipelines.offscreen.pipeline = std::move(mainRasterizationPipeline);
}

void MainApp::createPbrRasterizationPipeline()
{
	VertexInputState vertexInputState{};
	vertexInputState.bindingDescriptions.reserve(1);
	vertexInputState.attributeDescriptions.reserve(7);

	VkVertexInputBindingDescription bindingDescription{};
	bindingDescription.binding = 0;
	bindingDescription.stride = sizeof(vulkr::gltf::SceneAsset::Vertex);
	bindingDescription.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
	vertexInputState.bindingDescriptions.emplace_back(bindingDescription);

	// Position at location 0
	VkVertexInputAttributeDescription positionAttributeDescription;
	positionAttributeDescription.location = 0;
	positionAttributeDescription.binding = 0;
	positionAttributeDescription.format = VK_FORMAT_R32G32B32_SFLOAT;
	positionAttributeDescription.offset = offsetof(vulkr::gltf::SceneAsset::Vertex, pos);
	// Normal at location 1
	VkVertexInputAttributeDescription normalAttributeDescription;
	normalAttributeDescription.location = 1;
	normalAttributeDescription.binding = 0;
	normalAttributeDescription.format = VK_FORMAT_R32G32B32_SFLOAT;
	normalAttributeDescription.offset = offsetof(vulkr::gltf::SceneAsset::Vertex, normal);
	// uv0 at location 2
	VkVertexInputAttributeDescription uv0AttributeDescription;
	uv0AttributeDescription.location = 2;
	uv0AttributeDescription.binding = 0;
	uv0AttributeDescription.format = VK_FORMAT_R32G32_SFLOAT;
	uv0AttributeDescription.offset = offsetof(vulkr::gltf::SceneAsset::Vertex, uv0);
	// uv1 at location 3
	VkVertexInputAttributeDescription uv1AttributeDescription;
	uv1AttributeDescription.location = 3;
	uv1AttributeDescription.binding = 0;
	uv1AttributeDescription.format = VK_FORMAT_R32G32_SFLOAT;
	uv1AttributeDescription.offset = offsetof(vulkr::gltf::SceneAsset::Vertex, uv1);
	// joint0 at location 4
	VkVertexInputAttributeDescription joint0AttributeDescription;
	joint0AttributeDescription.location = 4;
	joint0AttributeDescription.binding = 0;
	joint0AttributeDescription.format = VK_FORMAT_R32G32B32A32_UINT;
	joint0AttributeDescription.offset = offsetof(vulkr::gltf::SceneAsset::Vertex, joint0);
	// weight0 at location 5
	VkVertexInputAttributeDescription weight0AttributeDescription;
	weight0AttributeDescription.location = 5;
	weight0AttributeDescription.binding = 0;
	weight0AttributeDescription.format = VK_FORMAT_R32G32B32A32_SFLOAT;
	weight0AttributeDescription.offset = offsetof(vulkr::gltf::SceneAsset::Vertex, weight0);
	// color at location 6
	VkVertexInputAttributeDescription colorAttributeDescription;
	colorAttributeDescription.location = 6;
	colorAttributeDescription.binding = 0;
	colorAttributeDescription.format = VK_FORMAT_R32G32B32A32_SFLOAT;
	colorAttributeDescription.offset = offsetof(vulkr::gltf::SceneAsset::Vertex, color);

	vertexInputState.attributeDescriptions.emplace_back(positionAttributeDescription);
	vertexInputState.attributeDescriptions.emplace_back(normalAttributeDescription);
	vertexInputState.attributeDescriptions.emplace_back(uv0AttributeDescription);
	vertexInputState.attributeDescriptions.emplace_back(uv1AttributeDescription);
	vertexInputState.attributeDescriptions.emplace_back(joint0AttributeDescription);
	vertexInputState.attributeDescriptions.emplace_back(weight0AttributeDescription);
	vertexInputState.attributeDescriptions.emplace_back(colorAttributeDescription);

	InputAssemblyState inputAssemblyState{};
	inputAssemblyState.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	inputAssemblyState.primitiveRestartEnable = VK_FALSE;

	ViewportState viewportState{};
	VkViewport viewport{ 0.0f, 0.0f, static_cast<float>(swapchain->getProperties().imageExtent.width), static_cast<float>(swapchain->getProperties().imageExtent.height), 0.0f, 1.0f };
	viewportState.viewports.emplace_back(viewport);
	VkRect2D scissor{};
	scissor.offset = { 0, 0 };
	scissor.extent = swapchain->getProperties().imageExtent;
	viewportState.scissors.emplace_back(scissor);

	RasterizationState rasterizationState{};
	rasterizationState.depthClampEnable = VK_FALSE;
	rasterizationState.rasterizerDiscardEnable = VK_FALSE;
	rasterizationState.polygonMode = VK_POLYGON_MODE_FILL;
	rasterizationState.cullMode = VK_CULL_MODE_BACK_BIT;
	rasterizationState.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	rasterizationState.lineWidth = 1.0f;
	rasterizationState.depthBiasEnable = VK_FALSE;

	MultisampleState multisampleState{};
	multisampleState.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	multisampleState.sampleShadingEnable = VK_FALSE;

	DepthStencilState depthStencilState{};
	depthStencilState.depthTestEnable = VK_TRUE;
	depthStencilState.depthWriteEnable = VK_TRUE;
	// TODO: change this to VK_COMPARE_OP_GREATER: https://developer.nvidia.com/content/depth-precision-visualized , will need to also change the depthStencil clearValue to 0.0f instead of 1.0f
	depthStencilState.depthCompareOp = VK_COMPARE_OP_LESS;
	depthStencilState.depthBoundsTestEnable = VK_FALSE;
	depthStencilState.stencilTestEnable = VK_FALSE;

	ColorBlendAttachmentState colorBlendAttachmentState{};
	colorBlendAttachmentState.blendEnable = VK_FALSE;

	ColorBlendState colorBlendState{};
	colorBlendState.logicOpEnable = VK_FALSE;
	colorBlendState.logicOp = VK_LOGIC_OP_COPY;
	colorBlendState.attachments.emplace_back(colorBlendAttachmentState); // No blending for output image
	colorBlendState.attachments.emplace_back(colorBlendAttachmentState); // No blending for velocity image
	colorBlendState.blendConstants[0] = 0.0f;
	colorBlendState.blendConstants[1] = 0.0f;
	colorBlendState.blendConstants[2] = 0.0f;
	colorBlendState.blendConstants[3] = 0.0f;

	std::vector<VkDynamicState> dynamicStates;

	std::shared_ptr<ShaderSource> vertexShader = std::make_shared<ShaderSource>("forward_rendering/forward_gltf.vert.spv");
	VkSpecializationInfo vertexShaderSpecializationInfo;
	vertexShaderSpecializationInfo.mapEntryCount = 0;
	vertexShaderSpecializationInfo.dataSize = 0;

	std::shared_ptr<ShaderSource> fragmentShader = std::make_shared<ShaderSource>("forward_rendering/forward_gltf.frag.spv");
	struct SpecializationData
	{
		uint32_t maxLightCount;
	} specializationData;
	const std::array<VkSpecializationMapEntry, 1> entries{
		{
			{ 0u, offsetof(SpecializationData, maxLightCount), sizeof(uint32_t) }
		}
	};
	specializationData.maxLightCount = maxLightCount;

	VkSpecializationInfo fragmentShaderSpecializationInfo =
	{
		to_u32(entries.size()),
		entries.data(),
		to_u32(sizeof(SpecializationData)),
		&specializationData
	};

	// glTF materials marked doubleSided must keep their back faces, while single-sided materials are culled as before.
	const auto createPbrPipeline = [&](VkCullModeFlags cullMode) -> PipelineData
	{
		std::vector<ShaderModule> shaderModules;
		shaderModules.emplace_back(*device, VK_SHADER_STAGE_VERTEX_BIT, vertexShaderSpecializationInfo, vertexShader);
		shaderModules.emplace_back(*device, VK_SHADER_STAGE_FRAGMENT_BIT, fragmentShaderSpecializationInfo, fragmentShader);

		std::vector<VkDescriptorSetLayout> descriptorSetLayoutHandles{
			globalDescriptorSetLayout->getHandle(),
			objectDescriptorSetLayout->getHandle(),
			gltfMaterialSamplersDescriptorSetLayout->getHandle(),
			gltfNodeDescriptorSetLayout->getHandle(),
			gltfMaterialDescriptorSetLayout->getHandle()
		};

		std::vector<VkPushConstantRange> pushConstantRangeHandles;
		// The vertex shader reads the jitter from the same block as the fragment shader's material data
		VkPushConstantRange pushConstantRange{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(GltfPushConstants) };
		pushConstantRangeHandles.push_back(pushConstantRange);

		RasterizationState variantRasterizationState = rasterizationState;
		variantRasterizationState.cullMode = cullMode;

		std::unique_ptr<GraphicsPipelineState> pipelineState = std::make_unique<GraphicsPipelineState>(
			std::make_unique<PipelineLayout>(*device, shaderModules, descriptorSetLayoutHandles, pushConstantRangeHandles),
			*mainRenderPass.renderPass,
			vertexInputState,
			inputAssemblyState,
			viewportState,
			variantRasterizationState,
			multisampleState,
			depthStencilState,
			colorBlendState,
			dynamicStates
		);
		std::unique_ptr<GraphicsPipeline> pipeline = std::make_unique<GraphicsPipeline>(*device, *pipelineState, nullptr);

		return PipelineData{ std::move(pipeline), std::move(pipelineState) };
	};

	pipelines.pbr = createPbrPipeline(VK_CULL_MODE_BACK_BIT);
	pipelines.pbrDoubleSided = createPbrPipeline(VK_CULL_MODE_NONE);
}

void MainApp::createMrtGeometryBufferPipeline()
{
	VertexInputState vertexInputState{};
	vertexInputState.bindingDescriptions.reserve(1);
	vertexInputState.attributeDescriptions.reserve(7);

	VkVertexInputBindingDescription bindingDescription{};
	bindingDescription.binding = 0;
	bindingDescription.stride = sizeof(vulkr::gltf::SceneAsset::Vertex);
	bindingDescription.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
	vertexInputState.bindingDescriptions.emplace_back(bindingDescription);

	// Position at location 0
	VkVertexInputAttributeDescription positionAttributeDescription;
	positionAttributeDescription.location = 0;
	positionAttributeDescription.binding = 0;
	positionAttributeDescription.format = VK_FORMAT_R32G32B32_SFLOAT;
	positionAttributeDescription.offset = offsetof(vulkr::gltf::SceneAsset::Vertex, pos);
	// Normal at location 1
	VkVertexInputAttributeDescription normalAttributeDescription;
	normalAttributeDescription.location = 1;
	normalAttributeDescription.binding = 0;
	normalAttributeDescription.format = VK_FORMAT_R32G32B32_SFLOAT;
	normalAttributeDescription.offset = offsetof(vulkr::gltf::SceneAsset::Vertex, normal);
	// uv0 at location 2
	VkVertexInputAttributeDescription uv0AttributeDescription;
	uv0AttributeDescription.location = 2;
	uv0AttributeDescription.binding = 0;
	uv0AttributeDescription.format = VK_FORMAT_R32G32_SFLOAT;
	uv0AttributeDescription.offset = offsetof(vulkr::gltf::SceneAsset::Vertex, uv0);
	// uv1 at location 3
	VkVertexInputAttributeDescription uv1AttributeDescription;
	uv1AttributeDescription.location = 3;
	uv1AttributeDescription.binding = 0;
	uv1AttributeDescription.format = VK_FORMAT_R32G32_SFLOAT;
	uv1AttributeDescription.offset = offsetof(vulkr::gltf::SceneAsset::Vertex, uv1);
	// joint0 at location 4
	VkVertexInputAttributeDescription joint0AttributeDescription;
	joint0AttributeDescription.location = 4;
	joint0AttributeDescription.binding = 0;
	joint0AttributeDescription.format = VK_FORMAT_R32G32B32A32_UINT;
	joint0AttributeDescription.offset = offsetof(vulkr::gltf::SceneAsset::Vertex, joint0);
	// weight0 at location 5
	VkVertexInputAttributeDescription weight0AttributeDescription;
	weight0AttributeDescription.location = 5;
	weight0AttributeDescription.binding = 0;
	weight0AttributeDescription.format = VK_FORMAT_R32G32B32A32_SFLOAT;
	weight0AttributeDescription.offset = offsetof(vulkr::gltf::SceneAsset::Vertex, weight0);
	// color at location 6
	VkVertexInputAttributeDescription colorAttributeDescription;
	colorAttributeDescription.location = 6;
	colorAttributeDescription.binding = 0;
	colorAttributeDescription.format = VK_FORMAT_R32G32B32A32_SFLOAT;
	colorAttributeDescription.offset = offsetof(vulkr::gltf::SceneAsset::Vertex, color);

	vertexInputState.attributeDescriptions.emplace_back(positionAttributeDescription);
	vertexInputState.attributeDescriptions.emplace_back(normalAttributeDescription);
	vertexInputState.attributeDescriptions.emplace_back(uv0AttributeDescription);
	vertexInputState.attributeDescriptions.emplace_back(uv1AttributeDescription);
	vertexInputState.attributeDescriptions.emplace_back(joint0AttributeDescription);
	vertexInputState.attributeDescriptions.emplace_back(weight0AttributeDescription);
	vertexInputState.attributeDescriptions.emplace_back(colorAttributeDescription);

	InputAssemblyState inputAssemblyState{};
	inputAssemblyState.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	inputAssemblyState.primitiveRestartEnable = VK_FALSE;

	ViewportState viewportState{};
	VkViewport viewport{ 0.0f, 0.0f, static_cast<float>(swapchain->getProperties().imageExtent.width), static_cast<float>(swapchain->getProperties().imageExtent.height), 0.0f, 1.0f };
	viewportState.viewports.emplace_back(viewport);
	VkRect2D scissor{};
	scissor.offset = { 0, 0 };
	scissor.extent = swapchain->getProperties().imageExtent;
	viewportState.scissors.emplace_back(scissor);

	RasterizationState rasterizationState{};
	rasterizationState.depthClampEnable = VK_FALSE;
	rasterizationState.rasterizerDiscardEnable = VK_FALSE;
	rasterizationState.polygonMode = VK_POLYGON_MODE_FILL;
	rasterizationState.cullMode = VK_CULL_MODE_BACK_BIT; // Match the forward path; single-sided glTF materials must not render their back faces
	rasterizationState.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	rasterizationState.lineWidth = 1.0f;
	rasterizationState.depthBiasEnable = VK_FALSE;

	MultisampleState multisampleState{};
	multisampleState.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	multisampleState.sampleShadingEnable = VK_FALSE;

	DepthStencilState depthStencilState{};
	depthStencilState.depthTestEnable = VK_TRUE;
	depthStencilState.depthWriteEnable = VK_TRUE;
	// TODO: change this to VK_COMPARE_OP_GREATER: https://developer.nvidia.com/content/depth-precision-visualized , will need to also change the depthStencil clearValue to 0.0f instead of 1.0f
	depthStencilState.depthCompareOp = VK_COMPARE_OP_LESS;
	depthStencilState.depthBoundsTestEnable = VK_FALSE;
	depthStencilState.stencilTestEnable = VK_FALSE;

	ColorBlendAttachmentState colorBlendAttachmentState{};
	colorBlendAttachmentState.blendEnable = VK_FALSE;

	ColorBlendState colorBlendState{};
	colorBlendState.logicOpEnable = VK_FALSE;
	colorBlendState.logicOp = VK_LOGIC_OP_COPY;
	colorBlendState.attachments.emplace_back(colorBlendAttachmentState); // No blending for position image
	colorBlendState.attachments.emplace_back(colorBlendAttachmentState); // No blending for normal image
	colorBlendState.attachments.emplace_back(colorBlendAttachmentState); // No blending for uv0 image
	colorBlendState.attachments.emplace_back(colorBlendAttachmentState); // No blending for uv1 image
	colorBlendState.attachments.emplace_back(colorBlendAttachmentState); // No blending for color0 image
	colorBlendState.attachments.emplace_back(colorBlendAttachmentState); // No blending for materialIndex image
	colorBlendState.blendConstants[0] = 0.0f;
	colorBlendState.blendConstants[1] = 0.0f;
	colorBlendState.blendConstants[2] = 0.0f;
	colorBlendState.blendConstants[3] = 0.0f;

	std::vector<VkDynamicState> dynamicStates;

	std::shared_ptr<ShaderSource> vertexShader = std::make_shared<ShaderSource>("deferred_rendering/mrtGeometryBuffer.vert.spv");
	VkSpecializationInfo vertexShaderSpecializationInfo;
	vertexShaderSpecializationInfo.mapEntryCount = 0;
	vertexShaderSpecializationInfo.dataSize = 0;

	// The variants share vertex input, depth/stencil, color blend and push constants. Two things vary:
	// - alphaTest adds the per-material sampler set at set 3 and the ALPHA_TEST fragment shader whose alpha-cutoff
	//   discard is why the opaque pipeline stays separate (discard disables early depth testing for its draw);
	// - cullMode retains back faces for glTF materials marked doubleSided. The masked variant uses the forward
	//   path's per-material descriptor sets and never touches the deferred pass's large non-uniform sampler arrays.
	const auto createMrtGeometryBufferPipeline = [&](const char *fragmentShaderPath, bool alphaTest, VkCullModeFlags cullMode) -> PipelineData
	{
		std::shared_ptr<ShaderSource> fragmentShader = std::make_shared<ShaderSource>(fragmentShaderPath);
		VkSpecializationInfo fragmentShaderSpecializationInfo{};

		std::vector<ShaderModule> shaderModules;
		shaderModules.emplace_back(*device, VK_SHADER_STAGE_VERTEX_BIT, vertexShaderSpecializationInfo, vertexShader);
		shaderModules.emplace_back(*device, VK_SHADER_STAGE_FRAGMENT_BIT, fragmentShaderSpecializationInfo, fragmentShader);

		std::vector<VkDescriptorSetLayout> descriptorSetLayoutHandles{
			globalDescriptorSetLayout->getHandle(),
			objectDescriptorSetLayout->getHandle(),
			gltfNodeDescriptorSetLayout->getHandle()
		};
		if (alphaTest)
		{
			descriptorSetLayoutHandles.push_back(gltfMaterialSamplersDescriptorSetLayout->getHandle());
		}

		std::vector<VkPushConstantRange> pushConstantRangeHandles;
		VkPushConstantRange pushConstantRange{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(MrtGeometryBufferPushConstants) };
		pushConstantRangeHandles.push_back(pushConstantRange);

		RasterizationState variantRasterizationState = rasterizationState;
		variantRasterizationState.cullMode = cullMode;

		std::unique_ptr<GraphicsPipelineState> pipelineState = std::make_unique<GraphicsPipelineState>(
			std::make_unique<PipelineLayout>(*device, shaderModules, descriptorSetLayoutHandles, pushConstantRangeHandles),
			*mrtGeometryBufferRenderPass.renderPass,
			vertexInputState,
			inputAssemblyState,
			viewportState,
			variantRasterizationState,
			multisampleState,
			depthStencilState,
			colorBlendState,
			dynamicStates
		);
		std::unique_ptr<GraphicsPipeline> pipeline = std::make_unique<GraphicsPipeline>(*device, *pipelineState, nullptr);

		return PipelineData{ std::move(pipeline), std::move(pipelineState) };
	};

	pipelines.mrtGeometryBuffer = createMrtGeometryBufferPipeline("deferred_rendering/mrtGeometryBuffer.frag.spv", false, VK_CULL_MODE_BACK_BIT);
	pipelines.mrtGeometryBufferDoubleSided = createMrtGeometryBufferPipeline("deferred_rendering/mrtGeometryBuffer.frag.spv", false, VK_CULL_MODE_NONE);
	pipelines.mrtGeometryBufferAlphaTest = createMrtGeometryBufferPipeline("deferred_rendering/mrtGeometryBufferAlphaTest.frag.spv", true, VK_CULL_MODE_BACK_BIT);
	pipelines.mrtGeometryBufferAlphaTestDoubleSided = createMrtGeometryBufferPipeline("deferred_rendering/mrtGeometryBufferAlphaTest.frag.spv", true, VK_CULL_MODE_NONE);

	// OBJ geometry shares the G-buffer render pass, attachments and raster state, but uses the OBJ vertex layout
	// (position, normal, UV) and resolves per-triangle material indices through the instance's buffer address.
	VertexInputState objVertexInputState{};
	VkVertexInputBindingDescription objBindingDescription{};
	objBindingDescription.binding = 0u;
	objBindingDescription.stride = sizeof(VertexObj);
	objBindingDescription.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
	objVertexInputState.bindingDescriptions.emplace_back(objBindingDescription);

	VkVertexInputAttributeDescription objPositionAttributeDescription{ 0u, 0u, VK_FORMAT_R32G32B32_SFLOAT, offsetof(VertexObj, position) };
	VkVertexInputAttributeDescription objNormalAttributeDescription{ 1u, 0u, VK_FORMAT_R32G32B32_SFLOAT, offsetof(VertexObj, normal) };
	VkVertexInputAttributeDescription objUVAttributeDescription{ 3u, 0u, VK_FORMAT_R32G32_SFLOAT, offsetof(VertexObj, textureCoordinate) };
	objVertexInputState.attributeDescriptions.emplace_back(objPositionAttributeDescription);
	objVertexInputState.attributeDescriptions.emplace_back(objNormalAttributeDescription);
	objVertexInputState.attributeDescriptions.emplace_back(objUVAttributeDescription);

	std::shared_ptr<ShaderSource> objVertexShader = std::make_shared<ShaderSource>("deferred_rendering/mrtGeometryBufferObj.vert.spv");
	std::shared_ptr<ShaderSource> objFragmentShader = std::make_shared<ShaderSource>("deferred_rendering/mrtGeometryBufferObj.frag.spv");
	VkSpecializationInfo objVertexSpecializationInfo{};
	VkSpecializationInfo objFragmentSpecializationInfo{};

	std::vector<ShaderModule> objShaderModules;
	objShaderModules.emplace_back(*device, VK_SHADER_STAGE_VERTEX_BIT, objVertexSpecializationInfo, objVertexShader);
	objShaderModules.emplace_back(*device, VK_SHADER_STAGE_FRAGMENT_BIT, objFragmentSpecializationInfo, objFragmentShader);

	std::vector<VkDescriptorSetLayout> objDescriptorSetLayoutHandles{
		globalDescriptorSetLayout->getHandle(),
		objectDescriptorSetLayout->getHandle()
	};

	std::vector<VkPushConstantRange> objPushConstantRangeHandles;
	VkPushConstantRange objPushConstantRange{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(MrtGeometryBufferObjPushConstants) };
	objPushConstantRangeHandles.push_back(objPushConstantRange);

	std::unique_ptr<GraphicsPipelineState> objPipelineState = std::make_unique<GraphicsPipelineState>(
		std::make_unique<PipelineLayout>(*device, objShaderModules, objDescriptorSetLayoutHandles, objPushConstantRangeHandles),
		*mrtGeometryBufferRenderPass.renderPass,
		objVertexInputState,
		inputAssemblyState,
		viewportState,
		rasterizationState,
		multisampleState,
		depthStencilState,
		colorBlendState,
		dynamicStates
	);
	std::unique_ptr<GraphicsPipeline> objPipeline = std::make_unique<GraphicsPipeline>(*device, *objPipelineState, nullptr);
	pipelines.mrtGeometryBufferObj.pipelineState = std::move(objPipelineState);
	pipelines.mrtGeometryBufferObj.pipeline = std::move(objPipeline);
}


void MainApp::createDeferredShadingPipeline()
{
	VertexInputState vertexInputState{}; // No vertex inputs

	InputAssemblyState inputAssemblyState{};
	inputAssemblyState.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	inputAssemblyState.primitiveRestartEnable = VK_FALSE;

	ViewportState viewportState{};
	VkViewport viewport{ 0.0f, 0.0f, static_cast<float>(swapchain->getProperties().imageExtent.width), static_cast<float>(swapchain->getProperties().imageExtent.height), 0.0f, 1.0f };
	viewportState.viewports.emplace_back(viewport);
	VkRect2D scissor{};
	scissor.offset = { 0, 0 };
	scissor.extent = swapchain->getProperties().imageExtent;
	viewportState.scissors.emplace_back(scissor);

	RasterizationState rasterizationState{};
	rasterizationState.depthClampEnable = VK_FALSE;
	rasterizationState.rasterizerDiscardEnable = VK_FALSE;
	rasterizationState.polygonMode = VK_POLYGON_MODE_FILL;
	rasterizationState.cullMode = VK_CULL_MODE_FRONT_BIT;
	rasterizationState.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	rasterizationState.lineWidth = 1.0f;
	rasterizationState.depthBiasEnable = VK_FALSE;

	MultisampleState multisampleState{};
	multisampleState.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	multisampleState.sampleShadingEnable = VK_FALSE;

	DepthStencilState depthStencilState{};
	depthStencilState.depthTestEnable = VK_TRUE;
	depthStencilState.depthWriteEnable = VK_TRUE;
	// TODO: change this to VK_COMPARE_OP_GREATER: https://developer.nvidia.com/content/depth-precision-visualized , will need to also change the depthStencil clearValue to 0.0f instead of 1.0f
	depthStencilState.depthCompareOp = VK_COMPARE_OP_LESS;
	depthStencilState.depthBoundsTestEnable = VK_FALSE;
	depthStencilState.stencilTestEnable = VK_FALSE;

	ColorBlendAttachmentState colorBlendAttachmentState{};
	colorBlendAttachmentState.blendEnable = VK_FALSE;

	ColorBlendState colorBlendState{};
	colorBlendState.logicOpEnable = VK_FALSE;
	colorBlendState.logicOp = VK_LOGIC_OP_COPY;
	colorBlendState.attachments.emplace_back(colorBlendAttachmentState); // No blending for the output image
	colorBlendState.blendConstants[0] = 0.0f;
	colorBlendState.blendConstants[1] = 0.0f;
	colorBlendState.blendConstants[2] = 0.0f;
	colorBlendState.blendConstants[3] = 0.0f;

	std::vector<VkDynamicState> dynamicStates;

	std::shared_ptr<ShaderSource> vertexShader = std::make_shared<ShaderSource>("deferred_rendering/deferredShading.vert.spv");
	VkSpecializationInfo vertexShaderSpecializationInfo;
	vertexShaderSpecializationInfo.mapEntryCount = 0u;
	vertexShaderSpecializationInfo.dataSize = 0ull;

	std::shared_ptr<ShaderSource> fragmentShader = std::make_shared<ShaderSource>("deferred_rendering/deferredShading.frag.spv");
	struct SpecializationData
	{
		uint32_t maxLightCount;
		uint32_t totalMaterialCount;
	} specializationData;
	const std::array<VkSpecializationMapEntry, 2> entries{
		{
			{ 0u, offsetof(SpecializationData, maxLightCount), sizeof(uint32_t) },
			{ 1u, offsetof(SpecializationData, totalMaterialCount), sizeof(uint32_t) }
		}
	};
	specializationData.maxLightCount = maxLightCount;
	specializationData.totalMaterialCount = allGltfMaterials.size();

	VkSpecializationInfo fragmentShaderSpecializationInfo =
	{
		to_u32(entries.size()),
		entries.data(),
		to_u32(sizeof(SpecializationData)),
		&specializationData
	};

	std::vector<ShaderModule> shaderModules;
	shaderModules.emplace_back(*device, VK_SHADER_STAGE_VERTEX_BIT, vertexShaderSpecializationInfo, vertexShader);
	shaderModules.emplace_back(*device, VK_SHADER_STAGE_FRAGMENT_BIT, fragmentShaderSpecializationInfo, fragmentShader);

	std::vector<VkDescriptorSetLayout> descriptorSetLayoutHandles{
		globalDescriptorSetLayout->getHandle(),
		geometryBufferDescriptorSetLayout->getHandle(),
		allGltfMaterialSamplersDescriptorSetLayout->getHandle(),
		gltfMaterialDescriptorSetLayout->getHandle()
	};

	std::vector<VkPushConstantRange> pushConstantRangeHandles;
	VkPushConstantRange pushConstantRange{ VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(DeferredShadingPushConstants) };
	pushConstantRangeHandles.push_back(pushConstantRange);

	std::unique_ptr<GraphicsPipelineState> deferredShadingPipelineState = std::make_unique<GraphicsPipelineState>(
		std::make_unique<PipelineLayout>(*device, shaderModules, descriptorSetLayoutHandles, pushConstantRangeHandles),
		*deferredShadingRenderPass.renderPass,
		vertexInputState,
		inputAssemblyState,
		viewportState,
		rasterizationState,
		multisampleState,
		depthStencilState,
		colorBlendState,
		dynamicStates
	);
	std::unique_ptr<GraphicsPipeline> deferredShadingPipeline = std::make_unique<GraphicsPipeline>(*device, *deferredShadingPipelineState, nullptr);

	pipelines.deferredShading.pipelineState = std::move(deferredShadingPipelineState);
	pipelines.deferredShading.pipeline = std::move(deferredShadingPipeline);
}

void MainApp::createPostProcessingPipeline()
{
	// Fullscreen triangle; the vertex shader derives its positions from gl_VertexIndex, so there is no vertex input
	VertexInputState vertexInputState{};

	InputAssemblyState inputAssemblyState{};
	inputAssemblyState.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	inputAssemblyState.primitiveRestartEnable = VK_FALSE;

	ViewportState viewportState{};
	VkViewport viewport{ 0.0f, 0.0f, static_cast<float>(swapchain->getProperties().imageExtent.width), static_cast<float>(swapchain->getProperties().imageExtent.height), 0.0f, 1.0f };
	viewportState.viewports.emplace_back(viewport);
	VkRect2D scissor{};
	scissor.offset = { 0, 0 };
	scissor.extent = swapchain->getProperties().imageExtent;
	viewportState.scissors.emplace_back(scissor);

	RasterizationState rasterizationState{};
	rasterizationState.depthClampEnable = VK_FALSE;
	rasterizationState.rasterizerDiscardEnable = VK_FALSE;
	rasterizationState.polygonMode = VK_POLYGON_MODE_FILL;
	rasterizationState.cullMode = VK_CULL_MODE_NONE; // The winding of the fullscreen triangle is irrelevant
	rasterizationState.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	rasterizationState.lineWidth = 1.0f;
	rasterizationState.depthBiasEnable = VK_FALSE;

	MultisampleState multisampleState{};
	multisampleState.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	multisampleState.sampleShadingEnable = VK_FALSE;

	// The post process render pass does not have a depth attachment
	DepthStencilState depthStencilState{};
	depthStencilState.depthTestEnable = VK_FALSE;
	depthStencilState.depthWriteEnable = VK_FALSE;
	depthStencilState.depthCompareOp = VK_COMPARE_OP_ALWAYS;
	depthStencilState.depthBoundsTestEnable = VK_FALSE;
	depthStencilState.stencilTestEnable = VK_FALSE;

	// The resolve shader computes the blend between the current frame and the history itself
	ColorBlendAttachmentState colorBlendAttachmentState{};
	colorBlendAttachmentState.blendEnable = VK_FALSE;
	colorBlendAttachmentState.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

	ColorBlendState colorBlendState{};
	colorBlendState.logicOpEnable = VK_FALSE;
	colorBlendState.logicOp = VK_LOGIC_OP_COPY;
	colorBlendState.attachments.emplace_back(colorBlendAttachmentState);

	std::vector<VkDynamicState> dynamicStates;

	std::shared_ptr<ShaderSource> postProcessVertexShader = std::make_shared<ShaderSource>("post_processing/postProcess.vert.spv");
	VkSpecializationInfo postProcessVertexShaderSpecializationInfo;
	postProcessVertexShaderSpecializationInfo.mapEntryCount = 0;
	postProcessVertexShaderSpecializationInfo.dataSize = 0;
	std::shared_ptr<ShaderSource> postProcessFragmentShader = std::make_shared<ShaderSource>("post_processing/postProcess.frag.spv");
	VkSpecializationInfo postProcessFragmentShaderSpecializationInfo;
	postProcessFragmentShaderSpecializationInfo.mapEntryCount = 0;
	postProcessFragmentShaderSpecializationInfo.dataSize = 0;

	std::vector<ShaderModule> shaderModules;
	shaderModules.emplace_back(*device, VK_SHADER_STAGE_VERTEX_BIT, postProcessVertexShaderSpecializationInfo, postProcessVertexShader);
	shaderModules.emplace_back(*device, VK_SHADER_STAGE_FRAGMENT_BIT, postProcessFragmentShaderSpecializationInfo, postProcessFragmentShader);

	std::vector<VkDescriptorSetLayout> descriptorSetLayoutHandles{ postProcessingDescriptorSetLayout->getHandle() };

	std::vector<VkPushConstantRange> pushConstantRangeHandles;
	VkPushConstantRange postProcessPushConstantRange{ VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PostProcessPushConstants) };
	pushConstantRangeHandles.push_back(postProcessPushConstantRange);

	std::unique_ptr<GraphicsPipelineState> postProcessingPipelineState = std::make_unique<GraphicsPipelineState>(
		std::make_unique<PipelineLayout>(*device, shaderModules, descriptorSetLayoutHandles, pushConstantRangeHandles),
		*postRenderPass.renderPass,
		vertexInputState,
		inputAssemblyState,
		viewportState,
		rasterizationState,
		multisampleState,
		depthStencilState,
		colorBlendState,
		dynamicStates
	);
	std::unique_ptr<GraphicsPipeline> postProcessingPipeline = std::make_unique<GraphicsPipeline>(*device, *postProcessingPipelineState, nullptr);

	pipelines.postProcess.pipelineState = std::move(postProcessingPipelineState);
	pipelines.postProcess.pipeline = std::move(postProcessingPipeline);
}

void MainApp::createModelAnimationComputePipeline()
{
	std::shared_ptr<ShaderSource> computeShader = std::make_shared<ShaderSource>("animate.comp.spv");

	struct SpecializationData
	{
		uint32_t workGroupSize;
	} specializationData;
	const std::array<VkSpecializationMapEntry, 1> entries{
		{
			{ 0u, to_u32(0 * sizeof(uint32_t)),  sizeof(uint32_t) }
		}
	};
	specializationData.workGroupSize = m_workGroupSize;

	VkSpecializationInfo specializationInfo =
	{
		to_u32(entries.size()),
		entries.data(),
		to_u32(sizeof(SpecializationData)),
		&specializationData
	};

	std::vector<ShaderModule> shaderModules;
	shaderModules.emplace_back(*device, VK_SHADER_STAGE_COMPUTE_BIT, specializationInfo, computeShader);

	std::vector<VkDescriptorSetLayout> descriptorSetLayoutHandles{ objectDescriptorSetLayout->getHandle() };

	std::vector<VkPushConstantRange> pushConstantRangeHandles;
	VkPushConstantRange computePushConstantRange{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ComputePushConstants) };
	pushConstantRangeHandles.push_back(computePushConstantRange);

	std::unique_ptr<ComputePipelineState> computePipelineState = std::make_unique<ComputePipelineState>(
		std::make_unique<PipelineLayout>(*device, shaderModules, descriptorSetLayoutHandles, pushConstantRangeHandles)
	);
	std::unique_ptr<ComputePipeline> computePipeline = std::make_unique<ComputePipeline>(*device, *computePipelineState, nullptr);

	pipelines.computeModelAnimation.pipelineState = std::move(computePipelineState);
	pipelines.computeModelAnimation.pipeline = std::move(computePipeline);
}

void MainApp::createParticleCalculateComputePipeline()
{
	std::shared_ptr<ShaderSource> computeShader = std::make_shared<ShaderSource>("particle_system/particleCalculate.comp.spv");

	struct SpecializationData
	{
		uint32_t workGroupSize;
		uint32_t sharedDataSize;
		float gravity;
		float power;
		float soften;
	} specializationData;
	const std::array<VkSpecializationMapEntry, 5> entries{
		{
			{ 0u, offsetof(SpecializationData, workGroupSize), sizeof(uint32_t) },
			{ 1u, offsetof(SpecializationData, sharedDataSize), sizeof(uint32_t) },
			{ 2u, offsetof(SpecializationData, gravity), sizeof(float) },
			{ 3u, offsetof(SpecializationData, power), sizeof(float) },
			{ 4u, offsetof(SpecializationData, soften), sizeof(float) },
		}
	};
	specializationData.workGroupSize = m_workGroupSize;
	specializationData.sharedDataSize = m_workGroupSize / sizeof(glm::vec4);
	specializationData.gravity = 0.002f;
	specializationData.power = 0.75f;
	specializationData.soften = 0.05f;

	VkSpecializationInfo specializationInfo =
	{
		to_u32(entries.size()),
		entries.data(),
		to_u32(sizeof(SpecializationData)),
		&specializationData
	};

	std::vector<ShaderModule> shaderModules;
	shaderModules.emplace_back(*device, VK_SHADER_STAGE_COMPUTE_BIT, specializationInfo, computeShader);

	std::vector<VkDescriptorSetLayout> descriptorSetLayoutHandles{ particleComputeDescriptorSetLayout->getHandle() };

	std::vector<VkPushConstantRange> pushConstantRangeHandles;
	VkPushConstantRange computePushConstantRange{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ComputeParticlesPushConstants) };
	pushConstantRangeHandles.push_back(computePushConstantRange);

	std::unique_ptr<ComputePipelineState> computePipelineState = std::make_unique<ComputePipelineState>(
		std::make_unique<PipelineLayout>(*device, shaderModules, descriptorSetLayoutHandles, pushConstantRangeHandles)
	);
	std::unique_ptr<ComputePipeline> computePipeline = std::make_unique<ComputePipeline>(*device, *computePipelineState, nullptr);

	pipelines.computeParticleCalculate.pipelineState = std::move(computePipelineState);
	pipelines.computeParticleCalculate.pipeline = std::move(computePipeline);
}

void MainApp::createParticleIntegrateComputePipeline()
{
	std::shared_ptr<ShaderSource> computeShader = std::make_shared<ShaderSource>("particle_system/particleIntegrate.comp.spv");

	struct SpecializationData
	{
		uint32_t workGroupSize;
	} specializationData;
	const std::array<VkSpecializationMapEntry, 1> entries{
		{
			{ 0u, to_u32(0 * sizeof(uint32_t)), sizeof(uint32_t) }
		}
	};
	specializationData.workGroupSize = m_workGroupSize;

	VkSpecializationInfo specializationInfo =
	{
		to_u32(entries.size()),
		entries.data(),
		to_u32(sizeof(SpecializationData)),
		&specializationData
	};

	std::vector<ShaderModule> shaderModules;
	shaderModules.emplace_back(*device, VK_SHADER_STAGE_COMPUTE_BIT, specializationInfo, computeShader);

	std::vector<VkDescriptorSetLayout> descriptorSetLayoutHandles{ particleComputeDescriptorSetLayout->getHandle(), objectDescriptorSetLayout->getHandle() };

	std::vector<VkPushConstantRange> pushConstantRangeHandles;
	VkPushConstantRange computePushConstantRange{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ComputeParticlesPushConstants) };
	pushConstantRangeHandles.push_back(computePushConstantRange);

	std::unique_ptr<ComputePipelineState> computePipelineState = std::make_unique<ComputePipelineState>(
		std::make_unique<PipelineLayout>(*device, shaderModules, descriptorSetLayoutHandles, pushConstantRangeHandles)
	);
	std::unique_ptr<ComputePipeline> computePipeline = std::make_unique<ComputePipeline>(*device, *computePipelineState, nullptr);

	pipelines.computeParticleIntegrate.pipelineState = std::move(computePipelineState);
	pipelines.computeParticleIntegrate.pipeline = std::move(computePipeline);
}

void MainApp::createFramebuffers()
{
	for (uint32_t i = 0; i < maxFramesInFlight; ++i)
	{
		std::vector<VkImageView> offscreenAttachments{ outputImageView->getHandle(), velocityImageView->getHandle(), depthImageView->getHandle() };
		frameData.offscreenFramebuffers[i] = std::make_unique<Framebuffer>(*device, *swapchain, *mainRenderPass.renderPass, offscreenAttachments);
		setDebugUtilsObjectName(device->getHandle(), frameData.offscreenFramebuffers[i]->getHandle(), "outputImageFramebuffer for frame #" + std::to_string(i));

		// Shared by the TAA resolve and the UI composite passes; the two render passes are compatible because
		// they only differ in their load operations
		std::vector<VkImageView> postProcessingAttachments{ postProcessImageView->getHandle() };
		frameData.postProcessFramebuffers[i] = std::make_unique<Framebuffer>(*device, *swapchain, *postRenderPass.renderPass, postProcessingAttachments);
		setDebugUtilsObjectName(device->getHandle(), frameData.postProcessFramebuffers[i]->getHandle(), "postProcessingFramebuffer for frame #" + std::to_string(i));

		std::vector<VkImageView> mrtGeometryBufferAttachments
		{
			positionImageView->getHandle(),
			normalImageView->getHandle(),
			uv0ImageView->getHandle(),
			uv1ImageView->getHandle(),
			color0ImageView->getHandle(),
			materialIndexImageView->getHandle(),
			depthImageView->getHandle()
		};
		frameData.geometryBufferFramebuffers[i] = std::make_unique<Framebuffer>(*device, *swapchain, *mrtGeometryBufferRenderPass.renderPass, mrtGeometryBufferAttachments);
		setDebugUtilsObjectName(device->getHandle(), frameData.geometryBufferFramebuffers[i]->getHandle(), "geometryBufferFramebuffer for frame #" + std::to_string(i));

		// The deferred shading pass only produces the scene color; the resolve pass samples it and the velocity
		// target is left untouched (TAA is only applied to the forward path)
		std::vector<VkImageView> deferredShadingAttachments{ outputImageView->getHandle(), depthImageView->getHandle() };
		frameData.deferredShadingFramebuffers[i] = std::make_unique<Framebuffer>(*device, *swapchain, *deferredShadingRenderPass.renderPass, deferredShadingAttachments);
		setDebugUtilsObjectName(device->getHandle(), frameData.deferredShadingFramebuffers[i]->getHandle(), "deferredShadingFramebuffers for frame #" + std::to_string(i));
	}

	// Set clear values
	offscreenFramebufferClearValues.resize(3);
	offscreenFramebufferClearValues[0].color = { 1.0f, 1.0f, 1.0f, 1.0f }; // outputImage
	offscreenFramebufferClearValues[1].color = { 0.0f, 0.0f, 0.0f, 0.0f }; // velocity buffer (no motion)
	offscreenFramebufferClearValues[2].depthStencil = { 1.0f, 0u };

	geometryBufferFramebufferClearValues.resize(7);
	geometryBufferFramebufferClearValues[0].color = { 0.0f, 0.0f, 0.0f, 0.0f }; // positionBuffer
	geometryBufferFramebufferClearValues[1].color = { 0.0f, 0.0f, 0.0f, 0.0f }; // normalBuffer
	geometryBufferFramebufferClearValues[2].color = { 0.0f, 0.0f, 0.0f, 0.0f }; // uv0 buffer
	geometryBufferFramebufferClearValues[3].color = { 0.0f, 0.0f, 0.0f, 0.0f }; // uv1 buffer
	geometryBufferFramebufferClearValues[4].color = { 0.0f, 0.0f, 0.0f, 0.0f }; // color0 buffer
	geometryBufferFramebufferClearValues[5].color = { 0.0f, 0.0f, 0.0f, 0.0f }; // materialIndex buffer
	geometryBufferFramebufferClearValues[6].depthStencil = { 1.0f, 0u };

	deferredShadingFramebufferClearValues.resize(2);
	// outputImage; IMPORTANT: the background clear color is set in the deferredShading.frag method itself since we render a full quad in the deferred step hence the shader is executed for every output pixel
	deferredShadingFramebufferClearValues[0].color = { 1.0f, 1.0f, 1.0f, 1.0f };
	deferredShadingFramebufferClearValues[1].depthStencil = { 1.0f, 0u };
}

void MainApp::createCommandPools()
{
	for (uint32_t i = 0; i < maxFramesInFlight; ++i)
	{
		frameData.commandPools[i] = std::make_unique<CommandPool>(*device, m_graphicsQueue->getFamilyIndex(), VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT);
		setDebugUtilsObjectName(device->getHandle(), frameData.commandPools[i]->getHandle(), "commandPool for frame #" + std::to_string(i));
	}

	for (uint8_t i = 0; i < std::thread::hardware_concurrency(); ++i)
	{
		initCommandPoolIds.push(i);
		initCommandPools.push_back(std::make_unique<CommandPool>(*device, m_graphicsQueue->getFamilyIndex(), VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT));
		setDebugUtilsObjectName(device->getHandle(), initCommandPools[i]->getHandle(), "initCommandPool #" + std::to_string(i));
	}
}

uint8_t MainApp::getInitCommandPoolId()
{
	std::unique_lock<std::mutex> lock(commandPoolMutex);
	commandPoolCv.wait(lock, [this]()
		{
			return !initCommandPoolIds.empty();
		});

	uint8_t id = initCommandPoolIds.front();
	initCommandPoolIds.pop();
	lock.release();
	commandPoolCv.notify_one();
	return id;
}
void MainApp::returnInitCommandPool(uint8_t commandPoolId)
{
	std::unique_lock<std::mutex> lock(commandPoolMutex);
	initCommandPoolIds.push(commandPoolId);
}

void MainApp::createCommandBuffers()
{
	if (commandBufferCountForFrame != 4) LOGEANDABORT("commandBufferCountForFrame should be 4");

	for (uint32_t i = 0; i < maxFramesInFlight; ++i)
	{
		frameData.commandBuffers[i][0] = std::make_unique<CommandBuffer>(*frameData.commandPools[i], VK_COMMAND_BUFFER_LEVEL_PRIMARY);
		setDebugUtilsObjectName(device->getHandle(), frameData.commandBuffers[i][0]->getHandle(), "compute/offscreen commandBuffer for frame #" + std::to_string(i));

		frameData.commandBuffers[i][1] = std::make_unique<CommandBuffer>(*frameData.commandPools[i], VK_COMMAND_BUFFER_LEVEL_PRIMARY);
		setDebugUtilsObjectName(device->getHandle(), frameData.commandBuffers[i][1]->getHandle(), "post-process commandBuffer for frame #" + std::to_string(i));

		frameData.commandBuffers[i][2] = std::make_unique<CommandBuffer>(*frameData.commandPools[i], VK_COMMAND_BUFFER_LEVEL_PRIMARY);
		setDebugUtilsObjectName(device->getHandle(), frameData.commandBuffers[i][2]->getHandle(), "image transfer commandBuffer for frame #" + std::to_string(i));

		frameData.commandBuffers[i][3] = std::make_unique<CommandBuffer>(*frameData.commandPools[i], VK_COMMAND_BUFFER_LEVEL_PRIMARY);
		setDebugUtilsObjectName(device->getHandle(), frameData.commandBuffers[i][3]->getHandle(), "geometry buffer pass commandBuffer for frame #" + std::to_string(i));
	}
}

void MainApp::copyBufferToImage(const Buffer &srcBuffer, const Image &dstImage, uint32_t width, uint32_t height)
{
	VkBufferImageCopy region{};
	region.bufferOffset = 0ull;
	region.bufferRowLength = 0u;
	region.bufferImageHeight = 0u;
	region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	region.imageSubresource.mipLevel = 0u;
	region.imageSubresource.baseArrayLayer = 0u;
	region.imageSubresource.layerCount = 1u;
	region.imageOffset = { 0, 0, 0 };
	region.imageExtent = { width, height, 1u };

	std::unique_ptr<CommandBuffer> commandBuffer = std::make_unique<CommandBuffer>(*frameData.commandPools[currentFrame], VK_COMMAND_BUFFER_LEVEL_PRIMARY);
	commandBuffer->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);
	vkCmdCopyBufferToImage(commandBuffer->getHandle(), srcBuffer.getHandle(), dstImage.getHandle(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region);
	commandBuffer->end();

	VkCommandBufferSubmitInfo commandBufferSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	commandBufferSubmitInfo.pNext = nullptr;
	commandBufferSubmitInfo.commandBuffer = commandBuffer->getHandle();
	commandBufferSubmitInfo.deviceMask = 0u;

	VkSubmitInfo2 submitInfo = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	submitInfo.pNext = nullptr;
	submitInfo.waitSemaphoreInfoCount = 0u;
	submitInfo.pWaitSemaphoreInfos = nullptr;
	submitInfo.commandBufferInfoCount = 1u;
	submitInfo.pCommandBufferInfos = &commandBufferSubmitInfo;
	submitInfo.signalSemaphoreInfoCount = 0u;
	submitInfo.pSignalSemaphoreInfos = nullptr;

	VK_CHECK(vkQueueSubmit2KHR(m_graphicsQueue->getHandle(), 1u, &submitInfo, VK_NULL_HANDLE));
	vkQueueWaitIdle(m_graphicsQueue->getHandle());
}

void MainApp::createDepthResources()
{
	VkFormat depthFormat = getSupportedDepthFormat(device->getPhysicalDevice().getHandle());

	VkExtent3D extent{ swapchain->getProperties().imageExtent.width, swapchain->getProperties().imageExtent.height, 1 };
	// If we don't propery synchronize between renderpasses that use the same depth buffer, we could have data hazards
	std::unique_ptr<Image> depthImage = std::make_unique<Image>(*device, depthFormat, extent, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VMA_MEMORY_USAGE_GPU_ONLY /* default values for remaining params */);
	depthImageView = std::make_unique<ImageView>(std::move(depthImage), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT, depthFormat);

	setDebugUtilsObjectName(device->getHandle(), depthImageView->getImage()->getHandle(), "depthImage");
	setDebugUtilsObjectName(device->getHandle(), depthImageView->getHandle(), "depthImageView");
}

std::unique_ptr<Image> MainApp::createTextureImage(const std::string &filename)
{
	int texWidth, texHeight, texChannels;

	stbi_uc *pixels = stbi_load(filename.c_str(), &texWidth, &texHeight, &texChannels, STBI_rgb_alpha);
	if (!pixels)
	{
		LOGEANDABORT("Failed to load texture image {}!", filename);
	}

	VkDeviceSize imageSize{ static_cast<VkDeviceSize>(texWidth * texHeight * 4) };
	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = imageSize;
	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

	std::unique_ptr<Buffer> stagingBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);
	stagingBuffer->update(pixels, static_cast<size_t>(imageSize));

	stbi_image_free(pixels);

	// Create the texture image
	VkExtent3D extent{ to_u32(texWidth), to_u32(texHeight), 1u };
	std::unique_ptr<Image> textureImage = std::make_unique<Image>(*device, VK_FORMAT_R8G8B8A8_SRGB, extent, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VMA_MEMORY_USAGE_GPU_ONLY /* default values for remaining params */);

	// Transition the texture image to be prepared as a destination target
	VkImageSubresourceRange subresourceRange = {};
	subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	subresourceRange.baseMipLevel = 0u;
	subresourceRange.levelCount = 1u;
	subresourceRange.baseArrayLayer = 0u;
	subresourceRange.layerCount = 1u;

	VkImageMemoryBarrier2 transitionTextureImageLayoutBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	transitionTextureImageLayoutBarrier.pNext = nullptr;
	transitionTextureImageLayoutBarrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE; // No dependencies
	transitionTextureImageLayoutBarrier.srcAccessMask = VK_ACCESS_2_NONE;
	transitionTextureImageLayoutBarrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT; // Image will be written to as transfer source
	transitionTextureImageLayoutBarrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
	transitionTextureImageLayoutBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	transitionTextureImageLayoutBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	transitionTextureImageLayoutBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionTextureImageLayoutBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionTextureImageLayoutBarrier.image = textureImage->getHandle();
	transitionTextureImageLayoutBarrier.subresourceRange = subresourceRange;

	VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dependencyInfo.pNext = nullptr;
	dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
	dependencyInfo.memoryBarrierCount = 0u;
	dependencyInfo.pMemoryBarriers = nullptr;
	dependencyInfo.bufferMemoryBarrierCount = 0u;
	dependencyInfo.pBufferMemoryBarriers = nullptr;
	dependencyInfo.imageMemoryBarrierCount = 1u;
	dependencyInfo.pImageMemoryBarriers = &transitionTextureImageLayoutBarrier;

	std::unique_ptr<CommandBuffer> commandBuffer = std::make_unique<CommandBuffer>(*frameData.commandPools[currentFrame], VK_COMMAND_BUFFER_LEVEL_PRIMARY);
	commandBuffer->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);
	vkCmdPipelineBarrier2KHR(commandBuffer->getHandle(), &dependencyInfo);
	commandBuffer->end();

	VkCommandBufferSubmitInfo commandBufferSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	commandBufferSubmitInfo.pNext = nullptr;
	commandBufferSubmitInfo.commandBuffer = commandBuffer->getHandle();
	commandBufferSubmitInfo.deviceMask = 0u;

	VkSubmitInfo2 submitInfo = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	submitInfo.pNext = nullptr;
	submitInfo.waitSemaphoreInfoCount = 0u;
	submitInfo.pWaitSemaphoreInfos = nullptr;
	submitInfo.commandBufferInfoCount = 1u;
	submitInfo.pCommandBufferInfos = &commandBufferSubmitInfo;
	submitInfo.signalSemaphoreInfoCount = 0u;
	submitInfo.pSignalSemaphoreInfos = nullptr;

	VK_CHECK(vkQueueSubmit2KHR(m_graphicsQueue->getHandle(), 1u, &submitInfo, VK_NULL_HANDLE));
	vkQueueWaitIdle(m_graphicsQueue->getHandle());

	copyBufferToImage(*stagingBuffer, *textureImage, to_u32(texWidth), to_u32(texHeight));

	// Transition the texture image to be prepared to be read by shaders
	transitionTextureImageLayoutBarrier.pNext = nullptr;
	transitionTextureImageLayoutBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT; // Wait for transfer to finish as the destination
	transitionTextureImageLayoutBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
	transitionTextureImageLayoutBarrier.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
	transitionTextureImageLayoutBarrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
	transitionTextureImageLayoutBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	transitionTextureImageLayoutBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	transitionTextureImageLayoutBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionTextureImageLayoutBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionTextureImageLayoutBarrier.image = textureImage->getHandle();
	transitionTextureImageLayoutBarrier.subresourceRange = subresourceRange;

	dependencyInfo.pNext = nullptr;
	dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
	dependencyInfo.memoryBarrierCount = 0u;
	dependencyInfo.pMemoryBarriers = nullptr;
	dependencyInfo.bufferMemoryBarrierCount = 0u;
	dependencyInfo.pBufferMemoryBarriers = nullptr;
	dependencyInfo.imageMemoryBarrierCount = 1u;
	dependencyInfo.pImageMemoryBarriers = &transitionTextureImageLayoutBarrier;

	commandBuffer->reset();
	commandBuffer->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);
	vkCmdPipelineBarrier2KHR(commandBuffer->getHandle(), &dependencyInfo);
	commandBuffer->end();

	// Use the same submit info
	VK_CHECK(vkQueueSubmit2KHR(m_graphicsQueue->getHandle(), 1u, &submitInfo, VK_NULL_HANDLE));
	vkQueueWaitIdle(m_graphicsQueue->getHandle());

	return textureImage;
}

void MainApp::createTextureSampler()
{
	VkSamplerCreateInfo samplerInfo{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
	samplerInfo.magFilter = VK_FILTER_NEAREST;
	samplerInfo.minFilter = VK_FILTER_NEAREST;
	samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	samplerInfo.anisotropyEnable = VK_TRUE;
	samplerInfo.maxAnisotropy = device->getPhysicalDevice().getProperties().limits.maxSamplerAnisotropy;
	samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
	samplerInfo.unnormalizedCoordinates = VK_FALSE;
	samplerInfo.compareEnable = VK_FALSE;
	samplerInfo.compareOp = VK_COMPARE_OP_ALWAYS;
	samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
	samplerInfo.mipLodBias = 0.0f;
	samplerInfo.minLod = 0.0f;
	samplerInfo.maxLod = 0.0f;

	textureSampler = std::make_unique<Sampler>(*device, samplerInfo);
}

void MainApp::createGBufferSampler()
{
	VkSamplerCreateInfo samplerInfo{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
	samplerInfo.magFilter = VK_FILTER_NEAREST;
	samplerInfo.minFilter = VK_FILTER_NEAREST;
	samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	samplerInfo.anisotropyEnable = VK_FALSE;
	samplerInfo.maxAnisotropy = device->getPhysicalDevice().getProperties().limits.maxSamplerAnisotropy;
	samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
	samplerInfo.unnormalizedCoordinates = VK_FALSE;
	samplerInfo.compareEnable = VK_FALSE;
	samplerInfo.compareOp = VK_COMPARE_OP_ALWAYS;
	samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
	samplerInfo.mipLodBias = 0.0f;
	samplerInfo.minLod = 0.0f;
	samplerInfo.maxLod = 0.0f;

	gBufferSampler = std::make_unique<Sampler>(*device, samplerInfo);
}

void MainApp::createTaaSampler()
{
	// Linear filtering gives the history reprojection sub-pixel accuracy; clamping to the edge keeps
	// out-of-range reprojection coordinates on the image instead of wrapping around to the opposite side
	VkSamplerCreateInfo samplerInfo{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
	samplerInfo.magFilter = VK_FILTER_LINEAR;
	samplerInfo.minFilter = VK_FILTER_LINEAR;
	samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	samplerInfo.anisotropyEnable = VK_FALSE;
	samplerInfo.maxAnisotropy = 1.0f;
	samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
	samplerInfo.unnormalizedCoordinates = VK_FALSE;
	samplerInfo.compareEnable = VK_FALSE;
	samplerInfo.compareOp = VK_COMPARE_OP_ALWAYS;
	samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
	samplerInfo.mipLodBias = 0.0f;
	samplerInfo.minLod = 0.0f;
	samplerInfo.maxLod = 0.0f;

	taaSampler = std::make_unique<Sampler>(*device, samplerInfo);
}

void MainApp::copyBufferToBuffer(const Buffer &srcBuffer, const Buffer &dstBuffer, VkDeviceSize size)
{
	VkBufferCopy bufferCopyRegion{};
	bufferCopyRegion.srcOffset = 0ull;
	bufferCopyRegion.dstOffset = 0ull;
	bufferCopyRegion.size = size;

	std::unique_ptr<CommandBuffer> commandBuffer = std::make_unique<CommandBuffer>(*frameData.commandPools[currentFrame], VK_COMMAND_BUFFER_LEVEL_PRIMARY);
	commandBuffer->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);

	vkCmdCopyBuffer(commandBuffer->getHandle(), srcBuffer.getHandle(), dstBuffer.getHandle(), 1, &bufferCopyRegion);

	// Execute a transfer to the compute queue, if necessary
	if (m_graphicsQueue->getFamilyIndex() != m_transferQueue->getFamilyIndex())
	{
		LOGEANDABORT("Cases when the graphics and transfer queue are not the same are not supported yet. This logic requires verification as well.");

		VkBufferMemoryBarrier2 bufferMemoryBarrier{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
		bufferMemoryBarrier.pNext = nullptr;
		bufferMemoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
		bufferMemoryBarrier.srcAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT;
		bufferMemoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		bufferMemoryBarrier.dstAccessMask = 0u;
		bufferMemoryBarrier.srcQueueFamilyIndex = m_graphicsQueue->getFamilyIndex();
		bufferMemoryBarrier.dstQueueFamilyIndex = m_graphicsQueue->getFamilyIndex();
		bufferMemoryBarrier.buffer = srcBuffer.getHandle();
		bufferMemoryBarrier.offset = 0u;
		bufferMemoryBarrier.size = size;

		VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dependencyInfo.pNext = nullptr;
		dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
		dependencyInfo.memoryBarrierCount = 0u;
		dependencyInfo.pMemoryBarriers = nullptr;
		dependencyInfo.bufferMemoryBarrierCount = 1u;
		dependencyInfo.pBufferMemoryBarriers = &bufferMemoryBarrier;
		dependencyInfo.imageMemoryBarrierCount = 0u;
		dependencyInfo.pImageMemoryBarriers = nullptr;

		vkCmdPipelineBarrier2KHR(commandBuffer->getHandle(), &dependencyInfo);
	}

	commandBuffer->end();

	VkCommandBufferSubmitInfo commandBufferSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	commandBufferSubmitInfo.pNext = nullptr;
	commandBufferSubmitInfo.commandBuffer = commandBuffer->getHandle();
	commandBufferSubmitInfo.deviceMask = 0u;

	VkSubmitInfo2 submitInfo = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	submitInfo.pNext = nullptr;
	submitInfo.waitSemaphoreInfoCount = 0u;
	submitInfo.pWaitSemaphoreInfos = nullptr;
	submitInfo.commandBufferInfoCount = 1u;
	submitInfo.pCommandBufferInfos = &commandBufferSubmitInfo;
	submitInfo.signalSemaphoreInfoCount = 0u;
	submitInfo.pSignalSemaphoreInfos = nullptr;

	VK_CHECK(vkQueueSubmit2KHR(m_graphicsQueue->getHandle(), 1u, &submitInfo, VK_NULL_HANDLE));
	vkQueueWaitIdle(m_graphicsQueue->getHandle());
}

void MainApp::createVertexBuffer(ObjModelRenderingData &objModelRenderingData, const ObjLoader &objLoader)
{
	VkDeviceSize bufferSize{ sizeof(objLoader.vertices[0]) * objLoader.vertices.size() };

	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = bufferSize;
	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;
	std::unique_ptr<Buffer> stagingBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);

	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | m_rayTracingBufferUsageFlags;
	memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;
	objModelRenderingData.vertexBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);

	void *mappedData = stagingBuffer->map();
	memcpy(mappedData, objLoader.vertices.data(), static_cast<size_t>(bufferSize));
	stagingBuffer->unmap();
	copyBufferToBuffer(*stagingBuffer, *(objModelRenderingData.vertexBuffer), bufferSize);
}

void MainApp::createIndexBuffer(ObjModelRenderingData &objModelRenderingData, const ObjLoader &objLoader)
{
	VkDeviceSize bufferSize{ sizeof(objLoader.indices[0]) * objLoader.indices.size() };

	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = bufferSize;
	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

	std::unique_ptr<Buffer> stagingBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);

	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | m_rayTracingBufferUsageFlags;
	memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

	objModelRenderingData.indexBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);

	void *mappedData = stagingBuffer->map();
	memcpy(mappedData, objLoader.indices.data(), static_cast<size_t>(bufferSize));
	stagingBuffer->unmap();
	stagingBuffer->flush();

	copyBufferToBuffer(*stagingBuffer, *(objModelRenderingData.indexBuffer), bufferSize);
}

void MainApp::createMaterialBuffer(ObjModelRenderingData &objModelRenderingData, const ObjLoader &objLoader)
{
	VkDeviceSize bufferSize{ sizeof(objLoader.materials[0]) * objLoader.materials.size() };

	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = bufferSize;
	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

	std::unique_ptr<Buffer> stagingBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);

	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | m_rayTracingBufferUsageFlags;
	memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

	objModelRenderingData.materialsBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);

	void *mappedData = stagingBuffer->map();
	memcpy(mappedData, objLoader.materials.data(), static_cast<size_t>(bufferSize));
	stagingBuffer->unmap();
	stagingBuffer->flush();
	copyBufferToBuffer(*stagingBuffer, *(objModelRenderingData.materialsBuffer), bufferSize);
}

void MainApp::createMaterialBuffer(GltfModelRenderingData &gltfModelRenderingData)
{
	std::vector<GltfMaterial> gltfMaterials{};
	for (auto &material : gltfModelRenderingData.gltfModel.materials)
	{
		GltfMaterial gltfMaterial{};

		gltfMaterial.emissiveFactor = material.emissiveFactor;
		// To save space, availabilty and texture coordinate set are combined
		// -1 = texture not used for this material, >= 0 texture used and index of texture coordinate set
		gltfMaterial.colorTextureSet = material.baseColorTexture != nullptr ? material.texCoordSets.baseColor : -1;
		gltfMaterial.normalTextureSet = material.normalTexture != nullptr ? material.texCoordSets.normal : -1;
		gltfMaterial.occlusionTextureSet = material.occlusionTexture != nullptr ? material.texCoordSets.occlusion : -1;
		gltfMaterial.emissiveTextureSet = material.emissiveTexture != nullptr ? material.texCoordSets.emissive : -1;
		gltfMaterial.alphaMask = static_cast<float>(material.alphaMode == gltf::Material::ALPHAMODE_MASK);
		gltfMaterial.alphaMaskCutoff = material.alphaCutoff;
		gltfMaterial.emissiveStrength = material.emissiveStrength;
		gltfMaterial.normalScale = material.normalScale;

		// TODO: glTF specs states that metallic roughness should be preferred, even if specular glosiness is present

		if (material.pbrWorkflows.metallicRoughness)
		{
			// Metallic roughness workflow
			gltfMaterial.workflow = static_cast<float>(PBR_WORKFLOW_METALLIC_ROUGHNESS);
			gltfMaterial.baseColorFactor = material.baseColorFactor;
			gltfMaterial.metallicFactor = material.metallicFactor;
			gltfMaterial.roughnessFactor = material.roughnessFactor;
			gltfMaterial.PhysicalDescriptorTextureSet = material.metallicRoughnessTexture != nullptr ? material.texCoordSets.metallicRoughness : -1;
			gltfMaterial.colorTextureSet = material.baseColorTexture != nullptr ? material.texCoordSets.baseColor : -1;
		}

		if (material.pbrWorkflows.specularGlossiness)
		{
			// Specular glossiness workflow
			gltfMaterial.workflow = static_cast<float>(PBR_WORKFLOW_SPECULAR_GLOSINESS);
			gltfMaterial.PhysicalDescriptorTextureSet = material.extension.specularGlossinessTexture != nullptr ? material.texCoordSets.specularGlossiness : -1;
			gltfMaterial.colorTextureSet = material.extension.diffuseTexture != nullptr ? material.texCoordSets.baseColor : -1;
			gltfMaterial.diffuseFactor = material.extension.diffuseFactor;
			gltfMaterial.specularFactor = glm::vec4(material.extension.specularFactor, 1.0f);
		}

		gltfMaterials.push_back(gltfMaterial);
		allGltfMaterials.push_back(gltfMaterial);
	}

	VkDeviceSize bufferSize{ gltfMaterials.size() * sizeof(GltfMaterial) };

	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = bufferSize;
	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

	std::unique_ptr<Buffer> stagingBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);

	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | m_rayTracingBufferUsageFlags;
	memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

	gltfModelRenderingData.materialsBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);

	void *mappedData = stagingBuffer->map();
	memcpy(mappedData, gltfMaterials.data(), static_cast<size_t>(bufferSize));
	stagingBuffer->unmap();
	stagingBuffer->flush();
	copyBufferToBuffer(*stagingBuffer, *(gltfModelRenderingData.materialsBuffer), bufferSize);
}

void MainApp::createMaterialIndicesBuffer(ObjModelRenderingData &objModelRenderingData, const ObjLoader &objLoader)
{
	VkDeviceSize bufferSize{ sizeof(objLoader.materialIndices[0]) * objLoader.materialIndices.size() };

	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = bufferSize;
	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

	std::unique_ptr<Buffer> stagingBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);

	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | m_rayTracingBufferUsageFlags;
	memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

	objModelRenderingData.materialsIndexBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);

	void *mappedData = stagingBuffer->map();
	memcpy(mappedData, objLoader.materialIndices.data(), static_cast<size_t>(bufferSize));
	stagingBuffer->unmap();
	stagingBuffer->flush();
	copyBufferToBuffer(*stagingBuffer, *(objModelRenderingData.materialsIndexBuffer), bufferSize);
}

void MainApp::createUniformBuffers()
{
	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = sizeof(CameraData);
	bufferInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_CPU_TO_GPU; // TODO: we should use staging buffers instead

	cameraBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);
	setDebugUtilsObjectName(device->getHandle(), cameraBuffer->getHandle(), "cameraBuffer");

	bufferInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

	previousFrameCameraBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);
	setDebugUtilsObjectName(device->getHandle(), previousFrameCameraBuffer->getHandle(), "previousFrameCameraBuffer");

	bufferInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
	bufferInfo.size = sizeof(LightData) * maxLightCount;

	lightBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);
	setDebugUtilsObjectName(device->getHandle(), lightBuffer->getHandle(), "lightBuffer");
}

void MainApp::createSSBOs()
{
	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = sizeof(ObjInstance) * maxObjInstanceCount;
	bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_CPU_TO_GPU; // TODO: we should use staging buffers instead

	// Create obj instance buffer
	objInstanceBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);
	setDebugUtilsObjectName(device->getHandle(), objInstanceBuffer->getHandle(), "objInstanceBuffer");

	// Create previous frame obj instance buffer
	bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	previousFrameObjInstanceBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);
	setDebugUtilsObjectName(device->getHandle(), previousFrameObjInstanceBuffer->getHandle(), "previousFrameObjInstanceBuffer");

	// Create gltf instance buffer
	bufferInfo.size = sizeof(GltfInstance) * maxGltfInstanceCount;
	bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	gltfInstanceBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);
	setDebugUtilsObjectName(device->getHandle(), gltfInstanceBuffer->getHandle(), "gltfInstanceBuffer");
}

// Setup and fill the compute shader storage buffers containing the particles
void MainApp::prepareParticleData()
{
	computeParticlesPushConstants.particleCount = to_u32(attractors.size()) * particlesPerAttractor;

	// Initial particle positions
	allParticleData.resize(computeParticlesPushConstants.particleCount);

	std::default_random_engine      rndEngine((unsigned)time(nullptr));
	std::normal_distribution<float> rndDistribution(0.0f, 1.0f);

	for (uint32_t i = 0; i < to_u32(attractors.size()); i++)
	{
		for (uint32_t j = 0; j < particlesPerAttractor; j++)
		{
			Particle &particle = allParticleData[i * particlesPerAttractor + j];

			// First particle in group as heavy center of gravity
			if (j == 0)
			{
				particle.position = glm::vec4(attractors[i] * 1.5f, 90000.0f);
				particle.velocity = glm::vec4(glm::vec4(0.0f));
			}
			else
			{
				// Position
				glm::vec3 position(attractors[i] + glm::vec3(rndDistribution(rndEngine), rndDistribution(rndEngine), rndDistribution(rndEngine)) * 0.75f);
				float     len = glm::length(glm::normalize(position - attractors[i]));
				position.y *= 2.0f - (len * len);

				// Velocity
				glm::vec3 angular = glm::vec3(0.5f, 1.5f, 0.5f) * (((i % 2) == 0) ? 1.0f : -1.0f);
				glm::vec3 velocity = glm::cross((position - attractors[i]), angular) + glm::vec3(rndDistribution(rndEngine), rndDistribution(rndEngine), rndDistribution(rndEngine) * 0.025f);

				float mass = (rndDistribution(rndEngine) * 0.5f + 0.5f) * 75.0f;
				particle.position = glm::vec4(position, mass);
				particle.velocity = glm::vec4(velocity, 0.0f);
			}

			// Color gradient offset
			particle.velocity.w = (float)i * 1.0f / static_cast<uint32_t>(attractors.size());
		}
	}

	particleBufferSize = allParticleData.size() * sizeof(Particle);

	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = particleBufferSize;
	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

	std::unique_ptr<Buffer> stagingBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);

	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
	memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

	void *mappedData = stagingBuffer->map();
	memcpy(mappedData, allParticleData.data(), static_cast<size_t>(particleBufferSize));
	stagingBuffer->unmap();
	stagingBuffer->flush();

	// SSBO won't be changed on the host after upload so copy to device local memory
	particleBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);
	setDebugUtilsObjectName(device->getHandle(), particleBuffer->getHandle(), "particleBuffer");
	copyBufferToBuffer(*stagingBuffer, *(particleBuffer), particleBufferSize);
}

void MainApp::createDescriptorPool()
{
	// Every glTF mesh node gets its own uniform buffer descriptor set, so size that count from the loaded scenes instead of guessing.
	uint32_t gltfMeshNodeCount{ 0u };
	uint32_t gltfMaterialCount{ 0u };
	for (const GltfModelRenderingData &gltfModelRenderingData : gltfModelRenderingDataList)
	{
		for (const gltf::Node *node : gltfModelRenderingData.gltfModel.linearNodes)
		{
			if (node->mesh)
			{
				++gltfMeshNodeCount;
			}
		}
		gltfMaterialCount += to_u32(gltfModelRenderingData.gltfModel.materials.size());
	}

	// Each glTF material owns a five-sampler set, and the deferred/ray tracing path repeats those five arrays for
	// every material in the combined buffer (glTF and converted OBJ materials) in one set.
	const uint32_t combinedImageSamplerCount{ gltfMaterialCount * 5u + to_u32(allGltfMaterials.size()) * 5u + to_u32(textureImageViews.size()) + 16u };

	std::vector<VkDescriptorPoolSize> poolSizes{
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, gltfMeshNodeCount + 16u },
		{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, gltfMeshNodeCount + 1000u },
		{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1000u },
		{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, combinedImageSamplerCount },
	};

	uint32_t maxSets = 0u;
	for (VkDescriptorPoolSize poolSize : poolSizes)
	{
		maxSets += poolSize.descriptorCount;
	}

	descriptorPool = std::make_unique<DescriptorPool>(*device, poolSizes, maxSets, 0);
}

void MainApp::createDescriptorSets()
{
	// Global Data Descriptor Set
	VkDescriptorSetAllocateInfo globalDescriptorSetAllocateInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	globalDescriptorSetAllocateInfo.descriptorPool = descriptorPool->getHandle();
	globalDescriptorSetAllocateInfo.descriptorSetCount = 1;
	globalDescriptorSetAllocateInfo.pSetLayouts = &globalDescriptorSetLayout->getHandle();
	globalDescriptorSet = std::make_unique<DescriptorSet>(*device, globalDescriptorSetAllocateInfo);
	setDebugUtilsObjectName(device->getHandle(), globalDescriptorSet->getHandle(), "globalDescriptorSet");

	VkDescriptorBufferInfo cameraBufferInfo{};
	cameraBufferInfo.buffer = cameraBuffer->getHandle();
	cameraBufferInfo.offset = 0;
	cameraBufferInfo.range = sizeof(CameraData);

	VkDescriptorBufferInfo lightBufferInfo{};
	lightBufferInfo.buffer = lightBuffer->getHandle();
	lightBufferInfo.offset = 0;
	lightBufferInfo.range = sizeof(LightData) * maxLightCount;

	// A VkWriteDescriptorSet only ever writes array elements of a single binding; bindings 0 and 1 need one write each
	VkWriteDescriptorSet writeGlobalCameraBuffer{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	writeGlobalCameraBuffer.dstSet = globalDescriptorSet->getHandle();
	writeGlobalCameraBuffer.dstBinding = 0;
	writeGlobalCameraBuffer.dstArrayElement = 0;
	writeGlobalCameraBuffer.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	writeGlobalCameraBuffer.descriptorCount = 1u;
	writeGlobalCameraBuffer.pBufferInfo = &cameraBufferInfo;
	writeGlobalCameraBuffer.pImageInfo = nullptr;
	writeGlobalCameraBuffer.pTexelBufferView = nullptr;

	VkWriteDescriptorSet writeGlobalLightBuffer{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	writeGlobalLightBuffer.dstSet = globalDescriptorSet->getHandle();
	writeGlobalLightBuffer.dstBinding = 1;
	writeGlobalLightBuffer.dstArrayElement = 0;
	writeGlobalLightBuffer.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	writeGlobalLightBuffer.descriptorCount = 1u;
	writeGlobalLightBuffer.pBufferInfo = &lightBufferInfo;
	writeGlobalLightBuffer.pImageInfo = nullptr;
	writeGlobalLightBuffer.pTexelBufferView = nullptr;

	// Object Instance Descriptor Set
	VkDescriptorSetAllocateInfo objectInstanceDescriptorSetAllocateInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	objectInstanceDescriptorSetAllocateInfo.descriptorPool = descriptorPool->getHandle();
	objectInstanceDescriptorSetAllocateInfo.descriptorSetCount = 1;
	objectInstanceDescriptorSetAllocateInfo.pSetLayouts = &objectDescriptorSetLayout->getHandle();
	objectDescriptorSet = std::make_unique<DescriptorSet>(*device, objectInstanceDescriptorSetAllocateInfo);
	setDebugUtilsObjectName(device->getHandle(), objectDescriptorSet->getHandle(), "objectDescriptorSet");

	VkDescriptorBufferInfo currentFrameObjInstanceBufferInfo{};
	currentFrameObjInstanceBufferInfo.buffer = objInstanceBuffer->getHandle();
	currentFrameObjInstanceBufferInfo.offset = 0;
	currentFrameObjInstanceBufferInfo.range = sizeof(ObjInstance) * maxObjInstanceCount;

	VkDescriptorBufferInfo currentFrameGltfInstanceBufferInfo{};
	currentFrameGltfInstanceBufferInfo.buffer = gltfInstanceBuffer->getHandle();
	currentFrameGltfInstanceBufferInfo.offset = 0;
	currentFrameGltfInstanceBufferInfo.range = sizeof(GltfInstance) * maxGltfInstanceCount;

	VkWriteDescriptorSet writeObjInstanceBuffer{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	writeObjInstanceBuffer.dstSet = objectDescriptorSet->getHandle();
	writeObjInstanceBuffer.dstBinding = 0;
	writeObjInstanceBuffer.dstArrayElement = 0;
	writeObjInstanceBuffer.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	writeObjInstanceBuffer.descriptorCount = 1u;
	writeObjInstanceBuffer.pBufferInfo = &currentFrameObjInstanceBufferInfo;
	writeObjInstanceBuffer.pImageInfo = nullptr;
	writeObjInstanceBuffer.pTexelBufferView = nullptr;

	VkWriteDescriptorSet writeGltfInstanceBuffer{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	writeGltfInstanceBuffer.dstSet = objectDescriptorSet->getHandle();
	writeGltfInstanceBuffer.dstBinding = 1;
	writeGltfInstanceBuffer.dstArrayElement = 0;
	writeGltfInstanceBuffer.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	writeGltfInstanceBuffer.descriptorCount = 1u;
	writeGltfInstanceBuffer.pBufferInfo = &currentFrameGltfInstanceBufferInfo;
	writeGltfInstanceBuffer.pImageInfo = nullptr;
	writeGltfInstanceBuffer.pTexelBufferView = nullptr;

	// Post Processing Descriptor Set
	VkDescriptorSetAllocateInfo postProcessingDescriptorSetAllocateInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	postProcessingDescriptorSetAllocateInfo.descriptorPool = descriptorPool->getHandle();
	postProcessingDescriptorSetAllocateInfo.descriptorSetCount = 1;
	postProcessingDescriptorSetAllocateInfo.pSetLayouts = &postProcessingDescriptorSetLayout->getHandle();
	postProcessingDescriptorSet = std::make_unique<DescriptorSet>(*device, postProcessingDescriptorSetAllocateInfo);
	setDebugUtilsObjectName(device->getHandle(), postProcessingDescriptorSet->getHandle(), "postProcessingDescriptorSet");

	// Bindings 0, 1 and 2 are the history image, velocity image and scene color image respectively. They are
	// sampled (not loaded/stored) so that the shader never has to declare a storage image format qualifier that
	// might disagree with the swapchain-derived formats, and so the history can be filtered when it is reprojected.
	VkDescriptorImageInfo historyImageInfo{};
	historyImageInfo.sampler = taaSampler->getHandle();
	historyImageInfo.imageView = historyImageView->getHandle();
	historyImageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
	VkDescriptorImageInfo velocityImageInfo{};
	velocityImageInfo.sampler = taaSampler->getHandle();
	velocityImageInfo.imageView = velocityImageView->getHandle();
	velocityImageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
	VkDescriptorImageInfo sceneColorImageInfo{};
	sceneColorImageInfo.sampler = taaSampler->getHandle();
	sceneColorImageInfo.imageView = outputImageView->getHandle();
	sceneColorImageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
	std::array<VkWriteDescriptorSet, 3> writePostProcessingDescriptorSets{};
	for (size_t i = 0; i < writePostProcessingDescriptorSets.size(); i++)
	{
		writePostProcessingDescriptorSets[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writePostProcessingDescriptorSets[i].dstSet = postProcessingDescriptorSet->getHandle();
		writePostProcessingDescriptorSets[i].dstBinding = static_cast<uint32_t>(i);
		writePostProcessingDescriptorSets[i].dstArrayElement = 0;
		writePostProcessingDescriptorSets[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		writePostProcessingDescriptorSets[i].descriptorCount = 1u;
	}
	writePostProcessingDescriptorSets[0].pImageInfo = &historyImageInfo;
	writePostProcessingDescriptorSets[1].pImageInfo = &velocityImageInfo;
	writePostProcessingDescriptorSets[2].pImageInfo = &sceneColorImageInfo;

	// Taa Descriptor Set
	VkDescriptorSetAllocateInfo taaDescriptorSetAllocateInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	taaDescriptorSetAllocateInfo.descriptorPool = descriptorPool->getHandle();
	taaDescriptorSetAllocateInfo.descriptorSetCount = 1;
	taaDescriptorSetAllocateInfo.pSetLayouts = &taaDescriptorSetLayout->getHandle();
	taaDescriptorSet = std::make_unique<DescriptorSet>(*device, taaDescriptorSetAllocateInfo);
	setDebugUtilsObjectName(device->getHandle(), taaDescriptorSet->getHandle(), "taaDescriptorSet");

	// Binding 0 is the previous frame camera buffer
	VkDescriptorBufferInfo previousFrameCameraBufferInfo{};
	previousFrameCameraBufferInfo.buffer = previousFrameCameraBuffer->getHandle();
	previousFrameCameraBufferInfo.offset = 0;
	previousFrameCameraBufferInfo.range = sizeof(CameraData);
	std::array<VkDescriptorBufferInfo, 1> taaUniformBufferInfos{ previousFrameCameraBufferInfo };

	VkWriteDescriptorSet writeTaaUniformBufferDescriptorSet{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	writeTaaUniformBufferDescriptorSet.dstSet = taaDescriptorSet->getHandle();
	writeTaaUniformBufferDescriptorSet.dstBinding = 0;
	writeTaaUniformBufferDescriptorSet.dstArrayElement = 0;
	writeTaaUniformBufferDescriptorSet.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	writeTaaUniformBufferDescriptorSet.descriptorCount = to_u32(taaUniformBufferInfos.size());
	writeTaaUniformBufferDescriptorSet.pBufferInfo = taaUniformBufferInfos.data();
	writeTaaUniformBufferDescriptorSet.pImageInfo = nullptr;
	writeTaaUniformBufferDescriptorSet.pTexelBufferView = nullptr;

	// Binding 1 is the previous frame object buffer
	VkDescriptorBufferInfo previousFrameObjInstanceBufferInfo{};
	previousFrameObjInstanceBufferInfo.buffer = previousFrameObjInstanceBuffer->getHandle();
	previousFrameObjInstanceBufferInfo.offset = 0;
	previousFrameObjInstanceBufferInfo.range = sizeof(ObjInstance) * maxObjInstanceCount;
	std::array<VkDescriptorBufferInfo, 1> taaStorageImageInfos{ previousFrameObjInstanceBufferInfo };

	VkWriteDescriptorSet writeTaaStorageBufferDescriptorSet{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	writeTaaStorageBufferDescriptorSet.dstSet = taaDescriptorSet->getHandle();
	writeTaaStorageBufferDescriptorSet.dstBinding = 1;
	writeTaaStorageBufferDescriptorSet.dstArrayElement = 0;
	writeTaaStorageBufferDescriptorSet.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	writeTaaStorageBufferDescriptorSet.descriptorCount = to_u32(taaStorageImageInfos.size());
	writeTaaStorageBufferDescriptorSet.pBufferInfo = taaStorageImageInfos.data();
	writeTaaStorageBufferDescriptorSet.pImageInfo = nullptr;
	writeTaaStorageBufferDescriptorSet.pTexelBufferView = nullptr;

	// Particle Buffer Descriptor Set
	VkDescriptorSetAllocateInfo particleComputeDescriptorSetAllocateInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	particleComputeDescriptorSetAllocateInfo.descriptorPool = descriptorPool->getHandle();
	particleComputeDescriptorSetAllocateInfo.descriptorSetCount = 1;
	particleComputeDescriptorSetAllocateInfo.pSetLayouts = &particleComputeDescriptorSetLayout->getHandle();
	particleComputeDescriptorSet = std::make_unique<DescriptorSet>(*device, particleComputeDescriptorSetAllocateInfo);
	setDebugUtilsObjectName(device->getHandle(), particleComputeDescriptorSet->getHandle(), "particleComputeDescriptorSet");

	// Binding 0 is the particle buffer
	VkDescriptorBufferInfo particleBufferInfo{};
	particleBufferInfo.buffer = particleBuffer->getHandle();
	particleBufferInfo.offset = 0;
	particleBufferInfo.range = sizeof(Particle) * computeParticlesPushConstants.particleCount;
	std::array<VkDescriptorBufferInfo, 1> particleComputeStorageBufferInfos{ particleBufferInfo };

	VkWriteDescriptorSet writeParticleComputeStorageBufferDescriptorSet{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	writeParticleComputeStorageBufferDescriptorSet.dstSet = particleComputeDescriptorSet->getHandle();
	writeParticleComputeStorageBufferDescriptorSet.dstBinding = 0;
	writeParticleComputeStorageBufferDescriptorSet.dstArrayElement = 0;
	writeParticleComputeStorageBufferDescriptorSet.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	writeParticleComputeStorageBufferDescriptorSet.descriptorCount = to_u32(particleComputeStorageBufferInfos.size());
	writeParticleComputeStorageBufferDescriptorSet.pBufferInfo = particleComputeStorageBufferInfos.data();
	writeParticleComputeStorageBufferDescriptorSet.pImageInfo = nullptr;
	writeParticleComputeStorageBufferDescriptorSet.pTexelBufferView = nullptr;

	// Texture Descriptor Set
	VkDescriptorSetAllocateInfo textureDescriptorSetAllocateInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	textureDescriptorSetAllocateInfo.descriptorPool = descriptorPool->getHandle();
	textureDescriptorSetAllocateInfo.descriptorSetCount = 1;
	textureDescriptorSetAllocateInfo.pSetLayouts = &textureDescriptorSetLayout->getHandle();
	textureDescriptorSet = std::make_unique<DescriptorSet>(*device, textureDescriptorSetAllocateInfo);
	setDebugUtilsObjectName(device->getHandle(), textureDescriptorSet->getHandle(), "textureDescriptorSet");

	std::vector<VkDescriptorImageInfo> textureImageInfos;
	for (auto &texture : textureImageViews)
	{
		VkDescriptorImageInfo textureImageInfo{};
		textureImageInfo.sampler = textureSampler->getHandle();
		textureImageInfo.imageView = texture->getHandle();
		textureImageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		textureImageInfos.push_back(textureImageInfo);
	}

	// Binding 0 is the texture image
	VkWriteDescriptorSet writeTextureDescriptorSet{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	writeTextureDescriptorSet.dstSet = textureDescriptorSet->getHandle();
	writeTextureDescriptorSet.dstBinding = 0;
	writeTextureDescriptorSet.dstArrayElement = 0;
	writeTextureDescriptorSet.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	writeTextureDescriptorSet.descriptorCount = to_u32(textureImageInfos.size());
	writeTextureDescriptorSet.pImageInfo = textureImageInfos.data();
	writeTextureDescriptorSet.pBufferInfo = nullptr;
	writeTextureDescriptorSet.pTexelBufferView = nullptr;

	// Geometry Buffer Descriptor Set
	VkDescriptorSetAllocateInfo geometryBufferDescriptorSetAllocateInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	geometryBufferDescriptorSetAllocateInfo.descriptorPool = descriptorPool->getHandle();
	geometryBufferDescriptorSetAllocateInfo.descriptorSetCount = 1u;
	geometryBufferDescriptorSetAllocateInfo.pSetLayouts = &geometryBufferDescriptorSetLayout->getHandle();
	geometryBufferDescriptorSet = std::make_unique<DescriptorSet>(*device, geometryBufferDescriptorSetAllocateInfo);
	setDebugUtilsObjectName(device->getHandle(), geometryBufferDescriptorSet->getHandle(), "geometryBufferDescriptorSet");

	VkDescriptorImageInfo positionImageInfo{};
	positionImageInfo.sampler = gBufferSampler->getHandle();
	positionImageInfo.imageView = positionImageView->getHandle();
	positionImageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	VkDescriptorImageInfo normalImageInfo{};
	normalImageInfo.sampler = gBufferSampler->getHandle();
	normalImageInfo.imageView = normalImageView->getHandle();
	normalImageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	VkDescriptorImageInfo uv0ImageInfo{};
	uv0ImageInfo.sampler = gBufferSampler->getHandle();
	uv0ImageInfo.imageView = uv0ImageView->getHandle();
	uv0ImageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	VkDescriptorImageInfo uv1ImageInfo{};
	uv1ImageInfo.sampler = gBufferSampler->getHandle();
	uv1ImageInfo.imageView = uv1ImageView->getHandle();
	uv1ImageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	VkDescriptorImageInfo color0ImageInfo{};
	color0ImageInfo.sampler = gBufferSampler->getHandle();
	color0ImageInfo.imageView = color0ImageView->getHandle();
	color0ImageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	VkDescriptorImageInfo materialIndexImageInfo{};
	materialIndexImageInfo.sampler = gBufferSampler->getHandle();
	materialIndexImageInfo.imageView = materialIndexImageView->getHandle();
	materialIndexImageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	// The geometry buffer set has one binding per image, so each one needs its own write
	std::array<VkDescriptorImageInfo, 6> geometryDataImageInfos
	{
		positionImageInfo,
		normalImageInfo,
		uv0ImageInfo,
		uv1ImageInfo,
		color0ImageInfo,
		materialIndexImageInfo
	};

	std::array<VkWriteDescriptorSet, 6> writeGeometryDescriptorSets{};
	for (size_t i = 0; i < writeGeometryDescriptorSets.size(); i++)
	{
		writeGeometryDescriptorSets[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writeGeometryDescriptorSets[i].dstSet = geometryBufferDescriptorSet->getHandle();
		writeGeometryDescriptorSets[i].dstBinding = static_cast<uint32_t>(i);
		writeGeometryDescriptorSets[i].dstArrayElement = 0;
		writeGeometryDescriptorSets[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		writeGeometryDescriptorSets[i].descriptorCount = 1u;
		writeGeometryDescriptorSets[i].pImageInfo = &geometryDataImageInfos[i];
	}

	std::array<VkWriteDescriptorSet, 17> writeDescriptorSets
	{
		writeGlobalCameraBuffer,
		writeGlobalLightBuffer,
		writeObjInstanceBuffer,
		writeGltfInstanceBuffer,

		writePostProcessingDescriptorSets[0],
		writePostProcessingDescriptorSets[1],
		writePostProcessingDescriptorSets[2],

		writeTaaUniformBufferDescriptorSet,
		writeTaaStorageBufferDescriptorSet,

		writeParticleComputeStorageBufferDescriptorSet,
		writeTextureDescriptorSet,

		writeGeometryDescriptorSets[0],
		writeGeometryDescriptorSets[1],
		writeGeometryDescriptorSets[2],
		writeGeometryDescriptorSets[3],
		writeGeometryDescriptorSets[4],
		writeGeometryDescriptorSets[5]
	};
	vkUpdateDescriptorSets(device->getHandle(), to_u32(writeDescriptorSets.size()), writeDescriptorSets.data(), 0, nullptr);


	// Per-Material descriptor sets. The bindless sampler arrays are indexed by the combined material index, so
	// OBJ materials (appended to allGltfMaterials when their model loaded) fill the same arrays as the glTF ones.
	// TODO currently we're passing in the textureImageViews[0] (could use historyImageView) as the "default" but it shouldn't be used based on the flag in GltfMaterial; 
	// should check if this works, this also assumes that there is atelast one texture
	VkDescriptorImageInfo defaultEmptyDescriptorImageInfo{};
	defaultEmptyDescriptorImageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	defaultEmptyDescriptorImageInfo.imageView = textureImageViews[0]->getHandle();
	defaultEmptyDescriptorImageInfo.sampler = textureSampler->getHandle();

	std::vector<VkDescriptorImageInfo> colorMaps(allGltfMaterials.size(), defaultEmptyDescriptorImageInfo);
	std::vector<VkDescriptorImageInfo> physicalDescriptorMaps(allGltfMaterials.size(), defaultEmptyDescriptorImageInfo);
	std::vector<VkDescriptorImageInfo> normalMaps(allGltfMaterials.size(), defaultEmptyDescriptorImageInfo);
	std::vector<VkDescriptorImageInfo> aoMaps(allGltfMaterials.size(), defaultEmptyDescriptorImageInfo);
	std::vector<VkDescriptorImageInfo> emissiveMaps(allGltfMaterials.size(), defaultEmptyDescriptorImageInfo);

	for (auto &gltfModelToRender : gltfModelRenderingDataList)
	{
		for (auto &material : gltfModelToRender.gltfModel.materials)
		{
			VkDescriptorSetAllocateInfo descriptorSetAllocInfo{};
			descriptorSetAllocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
			descriptorSetAllocInfo.descriptorPool = descriptorPool->getHandle();
			descriptorSetAllocInfo.pSetLayouts = &gltfMaterialSamplersDescriptorSetLayout->getHandle();
			descriptorSetAllocInfo.descriptorSetCount = 1u;
			VK_CHECK(vkAllocateDescriptorSets(device->getHandle(), &descriptorSetAllocInfo, &material.descriptorSet));

			const uint32_t perMaterialTextureCount = 5u;
			std::array<VkDescriptorImageInfo, perMaterialTextureCount> imageDescriptors = {
				defaultEmptyDescriptorImageInfo,
					defaultEmptyDescriptorImageInfo,
					material.normalTexture ? material.normalTexture->descriptor : defaultEmptyDescriptorImageInfo,
					material.occlusionTexture ? material.occlusionTexture->descriptor : defaultEmptyDescriptorImageInfo,
					material.emissiveTexture ? material.emissiveTexture->descriptor : defaultEmptyDescriptorImageInfo
			};

			// TODO: glTF specs states that metallic roughness should be preferred, even if specular glosiness is present

			if (material.pbrWorkflows.metallicRoughness)
			{
				if (material.baseColorTexture)
				{
					imageDescriptors[0] = material.baseColorTexture->descriptor;
				}
				if (material.metallicRoughnessTexture)
				{
					imageDescriptors[1] = material.metallicRoughnessTexture->descriptor;
				}
			}

			if (material.pbrWorkflows.specularGlossiness)
			{
				if (material.extension.diffuseTexture)
				{
					imageDescriptors[0] = material.extension.diffuseTexture->descriptor;
				}
				if (material.extension.specularGlossinessTexture)
				{
					imageDescriptors[1] = material.extension.specularGlossinessTexture->descriptor;
				}
			}

			std::array<VkWriteDescriptorSet, perMaterialTextureCount> writeDescriptorSets{};
			for (size_t i = 0; i < perMaterialTextureCount; i++)
			{
				writeDescriptorSets[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
				writeDescriptorSets[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
				writeDescriptorSets[i].descriptorCount = 1u;
				writeDescriptorSets[i].dstSet = material.descriptorSet;
				writeDescriptorSets[i].dstBinding = static_cast<uint32_t>(i);
				writeDescriptorSets[i].pImageInfo = &imageDescriptors[i];
			}

			vkUpdateDescriptorSets(device->getHandle(), static_cast<uint32_t>(writeDescriptorSets.size()), writeDescriptorSets.data(), 0, NULL);

			// Populate samplers at this material's slot in the combined arrays
			const uint32_t combinedMaterialIndex = gltfModelToRender.materialBufferOffset + material.index;
			colorMaps[combinedMaterialIndex] = imageDescriptors[0];
			physicalDescriptorMaps[combinedMaterialIndex] = imageDescriptors[1];
			normalMaps[combinedMaterialIndex] = imageDescriptors[2];
			aoMaps[combinedMaterialIndex] = imageDescriptors[3];
			emissiveMaps[combinedMaterialIndex] = imageDescriptors[4];
		}

		// Model node (matrices)
		{
			// Per-Node descriptor set
			for (auto &node : gltfModelToRender.gltfModel.nodes)
			{
				setupNodeDescriptorSet(node, gltfModelToRender.gltfModel.morphTargetBuffer.get());
			}
		}

		// Material Buffer per model
		{
			VkDescriptorSetAllocateInfo gltfMaterialsDescriptorSetAllocateInfo{};
			gltfMaterialsDescriptorSetAllocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
			gltfMaterialsDescriptorSetAllocateInfo.descriptorPool = descriptorPool->getHandle();
			gltfMaterialsDescriptorSetAllocateInfo.pSetLayouts = &gltfMaterialDescriptorSetLayout->getHandle();
			gltfMaterialsDescriptorSetAllocateInfo.descriptorSetCount = 1u;

			gltfModelToRender.materialsBufferDescriptorSet = std::make_unique<DescriptorSet>(*device, gltfMaterialsDescriptorSetAllocateInfo);

			VkDescriptorBufferInfo gltfMaterialBufferInfo{};
			gltfMaterialBufferInfo.buffer = gltfModelToRender.materialsBuffer->getHandle();
			gltfMaterialBufferInfo.offset = 0;
			gltfMaterialBufferInfo.range = sizeof(GltfMaterial) * gltfModelToRender.gltfModel.materials.size();

			VkWriteDescriptorSet writeDescriptorSet{};
			writeDescriptorSet.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writeDescriptorSet.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			writeDescriptorSet.descriptorCount = 1;
			writeDescriptorSet.dstSet = gltfModelToRender.materialsBufferDescriptorSet->getHandle();
			writeDescriptorSet.dstBinding = 0;
			writeDescriptorSet.pBufferInfo = &gltfMaterialBufferInfo;
			vkUpdateDescriptorSets(device->getHandle(), 1, &writeDescriptorSet, 0, nullptr);

		}
	}

	// OBJ materials only contribute their diffuse texture as the base colour map; the remaining maps stay at the
	// default image because their texture sets are -1 in the converted material.
	for (auto &objModelToRender : objModelRenderingDataList)
	{
		for (size_t materialIndex = 0u; materialIndex < objModelToRender.materialTextureIDs.size(); ++materialIndex)
		{
			const int32_t textureID = objModelToRender.materialTextureIDs[materialIndex];
			if (textureID >= 0)
			{
				colorMaps[objModelToRender.materialBufferOffset + materialIndex] = textureImageInfos[objModelToRender.txtOffset + static_cast<uint64_t>(textureID)];
			}
		}
	}

	{
		// TODO: move buffer copy out of this method
		// Create gltfMaterialsBuffer
		VkDeviceSize bufferSize{ sizeof(GltfMaterial) * allGltfMaterials.size() };

		VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		bufferInfo.size = bufferSize;
		bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
		bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

		VmaAllocationCreateInfo memoryInfo{};
		memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

		std::unique_ptr<Buffer> stagingBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);

		bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | m_rayTracingBufferUsageFlags;
		memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

		gltfMaterialsBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);

		void *mappedData = stagingBuffer->map();
		memcpy(mappedData, allGltfMaterials.data(), static_cast<size_t>(bufferSize));
		stagingBuffer->unmap();
		stagingBuffer->flush();
		copyBufferToBuffer(*stagingBuffer, *gltfMaterialsBuffer, bufferSize);

		// Create descriptor set
		VkDescriptorSetAllocateInfo gltfMaterialsDescriptorSetAllocateInfo{};
		gltfMaterialsDescriptorSetAllocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
		gltfMaterialsDescriptorSetAllocateInfo.descriptorPool = descriptorPool->getHandle();
		gltfMaterialsDescriptorSetAllocateInfo.pSetLayouts = &gltfMaterialDescriptorSetLayout->getHandle();
		gltfMaterialsDescriptorSetAllocateInfo.descriptorSetCount = 1u;
		gltfMaterialDescriptorSet = std::make_unique<DescriptorSet>(*device, gltfMaterialsDescriptorSetAllocateInfo);

		// Write to descriptor set
		VkDescriptorBufferInfo gltfMaterialBufferInfo{};
		gltfMaterialBufferInfo.buffer = gltfMaterialsBuffer->getHandle();
		gltfMaterialBufferInfo.offset = 0;
		gltfMaterialBufferInfo.range = bufferSize;

		VkWriteDescriptorSet writeDescriptorSet{};
		writeDescriptorSet.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writeDescriptorSet.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		writeDescriptorSet.descriptorCount = 1;
		writeDescriptorSet.dstSet = gltfMaterialDescriptorSet->getHandle();
		writeDescriptorSet.dstBinding = 0;
		writeDescriptorSet.pBufferInfo = &gltfMaterialBufferInfo;
		vkUpdateDescriptorSets(device->getHandle(), 1, &writeDescriptorSet, 0, nullptr);
	}

	// allGltfMaterialSamplersDescriptors
	{
		VkDescriptorSetAllocateInfo allGltfMaterialDescriptorSetAllocInfo{};
		allGltfMaterialDescriptorSetAllocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
		allGltfMaterialDescriptorSetAllocInfo.descriptorPool = descriptorPool->getHandle();
		allGltfMaterialDescriptorSetAllocInfo.pSetLayouts = &allGltfMaterialSamplersDescriptorSetLayout->getHandle();
		allGltfMaterialDescriptorSetAllocInfo.descriptorSetCount = 1u;
		allGltfMaterialSamplersDescriptorSet = std::make_unique<DescriptorSet>(*device, allGltfMaterialDescriptorSetAllocInfo);

		std::array<VkWriteDescriptorSet, 5> writeDescriptorSets{};
		for (size_t i = 0; i < 5; i++)
		{
			writeDescriptorSets[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writeDescriptorSets[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
			writeDescriptorSets[i].descriptorCount = allGltfMaterials.size();
			writeDescriptorSets[i].dstSet = allGltfMaterialSamplersDescriptorSet->getHandle();
			writeDescriptorSets[i].dstBinding = static_cast<uint32_t>(i);
		}
		writeDescriptorSets[0].pImageInfo = colorMaps.data();
		writeDescriptorSets[1].pImageInfo = physicalDescriptorMaps.data();
		writeDescriptorSets[2].pImageInfo = normalMaps.data();
		writeDescriptorSets[3].pImageInfo = aoMaps.data();
		writeDescriptorSets[4].pImageInfo = emissiveMaps.data();

		vkUpdateDescriptorSets(device->getHandle(), static_cast<uint32_t>(writeDescriptorSets.size()), writeDescriptorSets.data(), 0, NULL);
	}
}

void MainApp::setupNodeDescriptorSet(vulkr::gltf::Node *node, Buffer *morphTargetBuffer)
{
	if (node->mesh)
	{
		VkDescriptorSetAllocateInfo descriptorSetAllocInfo{};
		descriptorSetAllocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
		descriptorSetAllocInfo.descriptorPool = descriptorPool->getHandle();
		descriptorSetAllocInfo.pSetLayouts = &gltfNodeDescriptorSetLayout->getHandle();
		descriptorSetAllocInfo.descriptorSetCount = 1u;
		VK_CHECK(vkAllocateDescriptorSets(device->getHandle(), &descriptorSetAllocInfo, &node->mesh->uniformBuffer.descriptorSet));

		VkDescriptorBufferInfo morphBufferInfo{};
		morphBufferInfo.buffer = morphTargetBuffer->getHandle();
		morphBufferInfo.offset = 0;
		morphBufferInfo.range = VK_WHOLE_SIZE;

		std::array<VkWriteDescriptorSet, 2> writeDescriptorSets{};
		writeDescriptorSets[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writeDescriptorSets[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
		writeDescriptorSets[0].descriptorCount = 1;
		writeDescriptorSets[0].dstSet = node->mesh->uniformBuffer.descriptorSet;
		writeDescriptorSets[0].dstBinding = 0;
		writeDescriptorSets[0].pBufferInfo = &node->mesh->uniformBuffer.descriptor;

		writeDescriptorSets[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writeDescriptorSets[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		writeDescriptorSets[1].descriptorCount = 1;
		writeDescriptorSets[1].dstSet = node->mesh->uniformBuffer.descriptorSet;
		writeDescriptorSets[1].dstBinding = 1;
		writeDescriptorSets[1].pBufferInfo = &morphBufferInfo;

		vkUpdateDescriptorSets(device->getHandle(), static_cast<uint32_t>(writeDescriptorSets.size()), writeDescriptorSets.data(), 0, nullptr);
	}

	for (auto &child : node->children)
	{
		setupNodeDescriptorSet(child, morphTargetBuffer);
	}
}

void MainApp::createSemaphoreAndFencePools()
{
	semaphorePool = std::make_unique<SemaphorePool>(*device);
	fencePool = std::make_unique<FencePool>(*device);
}

void MainApp::loadTextureImages(const std::vector<std::string> &textureFiles)
{
	LOGD("Loading {} texture files..", std::to_string(textureFiles.size()));
	int x = 1;
	for (const std::string &textureFile : textureFiles)
	{
		LOGD(std::to_string(x++) + ": processing " + textureFile);

		std::unique_ptr<Image> imageOfTexture = createTextureImage(std::string("../../assets/textures/" + textureFile).c_str());
		VkFormat textureImageFormat = imageOfTexture->getFormat();

		std::unique_ptr<ImageView> texture = std::make_unique<ImageView>(std::move(imageOfTexture), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, textureImageFormat);
		textureImageViews.emplace_back(std::move(texture));
	}
}

void MainApp::setupSynchronizationObjects()
{
	imagesInFlight.resize(swapchain->getImages().size(), VK_NULL_HANDLE);

	// The semaphore that the output image copy signals and the presentation waits on is per swapchain image rather than
	// per frame, because presentation may still be using a frame's semaphore by the time that frame comes around again
	frameData.outputImageCopyFinishedSemaphores.resize(swapchain->getImages().size(), VK_NULL_HANDLE);
	for (size_t i = 0; i < frameData.outputImageCopyFinishedSemaphores.size(); ++i)
	{
		frameData.outputImageCopyFinishedSemaphores[i] = semaphorePool->requestSemaphore();
		setDebugUtilsObjectName(device->getHandle(), frameData.outputImageCopyFinishedSemaphores[i], "outputImageCopyFinishedSemaphores for swapchain image #" + std::to_string(i));
	}

	for (size_t i = 0; i < maxFramesInFlight; ++i)
	{
		frameData.imageAvailableSemaphores[i] = semaphorePool->requestSemaphore();
		frameData.geometryBufferPopulationFinishedSemaphores[i] = semaphorePool->requestSemaphore();
		frameData.offscreenRenderingFinishedSemaphores[i] = semaphorePool->requestSemaphore();
		frameData.postProcessRenderingFinishedSemaphores[i] = semaphorePool->requestSemaphore();
		frameData.computeParticlesFinishedSemaphores[i] = semaphorePool->requestSemaphore();

		frameData.inFlightFences[i] = fencePool->requestFence();

		setDebugUtilsObjectName(device->getHandle(), frameData.imageAvailableSemaphores[i], "imageAvailableSemaphores for frame #" + std::to_string(i));
		setDebugUtilsObjectName(device->getHandle(), frameData.geometryBufferPopulationFinishedSemaphores[i], "geometryBufferPopulationFinishedSemaphores for frame #" + std::to_string(i));
		setDebugUtilsObjectName(device->getHandle(), frameData.offscreenRenderingFinishedSemaphores[i], "offscreenRenderingFinishedSemaphores for frame #" + std::to_string(i));
		setDebugUtilsObjectName(device->getHandle(), frameData.postProcessRenderingFinishedSemaphores[i], "postProcessRenderingFinishedSemaphores for frame #" + std::to_string(i));
		setDebugUtilsObjectName(device->getHandle(), frameData.computeParticlesFinishedSemaphores[i], "computeParticlesFinishedSemaphores for frame #" + std::to_string(i));
	}
}

// Converts a Wavefront material into the combined material buffer the deferred shading pass (and the deferred
// G-buffer) index. OBJ shading has no metallic/roughness textures, so the metallic-roughness workflow with the
// shininess mapping used by the forward/ray tracing Cook-Torrance path is the closest representation.
static GltfMaterial createDeferredObjMaterial(const MaterialObj &material)
{
	GltfMaterial deferredMaterial{};
	deferredMaterial.baseColorFactor = glm::vec4(material.diffuse, material.dissolve);
	deferredMaterial.emissiveFactor = glm::vec4(0.0f); // The forward and ray tracing OBJ paths ignore emission
	deferredMaterial.workflow = static_cast<float>(PBR_WORKFLOW_METALLIC_ROUGHNESS_SRGB_TEXTURES);
	deferredMaterial.colorTextureSet = material.textureID >= 0 ? 0 : -1;
	deferredMaterial.PhysicalDescriptorTextureSet = -1;
	deferredMaterial.normalTextureSet = -1;
	deferredMaterial.occlusionTextureSet = -1;
	deferredMaterial.emissiveTextureSet = -1;
	deferredMaterial.metallicFactor = 0.0f;
	deferredMaterial.roughnessFactor = glm::clamp(1.0f - (material.shininess - 4.0f) / 252.0f, 0.05f, 1.0f);
	deferredMaterial.alphaMask = 0.0f;
	deferredMaterial.alphaMaskCutoff = 0.0f;
	deferredMaterial.emissiveStrength = 0.0f;
	deferredMaterial.normalScale = 1.0f;
	return deferredMaterial;
}

void MainApp::loadObjModel(const std::string &objFilePath)
{
	ObjModelRenderingData objModelRenderingData;
	ObjLoader objLoader;
	objLoader.loadModel(objFilePath.c_str());

	// Applying gamma correction to convert the ambient, diffuse and specular values from srgb non-linear to srgb linear prior to usage in shaders
	for (auto &m : objLoader.materials)
	{
		m.ambient = glm::pow(m.ambient, glm::vec3(2.2f));
		m.diffuse = glm::pow(m.diffuse, glm::vec3(2.2f));
		m.specular = glm::pow(m.specular, glm::vec3(2.2f));
	}

	// Append the converted materials in load order; the deferred pass resolves them as materialBufferOffset +
	// local material index, exactly like glTF primitives resolve their model's block.
	objModelRenderingData.materialBufferOffset = to_u32(allGltfMaterials.size());
	objModelRenderingData.materialTextureIDs.reserve(objLoader.materials.size());
	for (const MaterialObj &material : objLoader.materials)
	{
		allGltfMaterials.push_back(createDeferredObjMaterial(material));
		objModelRenderingData.materialTextureIDs.push_back(material.textureID);
	}

	objModelRenderingData.verticesCount = to_u32(objLoader.vertices.size());
	objModelRenderingData.indicesCount = to_u32(objLoader.indices.size());

#ifdef MULTI_THREAD
	std::scoped_lock<std::mutex> bufferLock(bufferMutex); // Lock
#endif
	createVertexBuffer(objModelRenderingData, objLoader);
	createIndexBuffer(objModelRenderingData, objLoader);
	createMaterialBuffer(objModelRenderingData, objLoader);
	createMaterialIndicesBuffer(objModelRenderingData, objLoader);

	std::string objNb = std::to_string(objModelRenderingDataList.size());
	setDebugUtilsObjectName(device->getHandle(), objModelRenderingData.vertexBuffer->getHandle(), (std::string("vertex_" + objNb).c_str()));
	setDebugUtilsObjectName(device->getHandle(), objModelRenderingData.indexBuffer->getHandle(), (std::string("index_" + objNb).c_str()));
	setDebugUtilsObjectName(device->getHandle(), objModelRenderingData.materialsBuffer->getHandle(), (std::string("mat_" + objNb).c_str()));
	setDebugUtilsObjectName(device->getHandle(), objModelRenderingData.materialsIndexBuffer->getHandle(), (std::string("matIdx_" + objNb).c_str()));

	objModelRenderingData.objFilePath = objFilePath;
	objModelRenderingData.txtOffset = static_cast<uint64_t>(textureImageViews.size());
	loadTextureImages(objLoader.textures);

	objModelRenderingDataList.push_back(std::move(objModelRenderingData));
}

void MainApp::loadGltfModel(const std::string &gltfFilePath)
{
	LOGD("Started loading scene from {}", gltfFilePath);
	GltfModelRenderingData gltfModelRenderingData;
	gltfModelRenderingData.filePath = gltfFilePath;
	animationIndex = 0;
	animationTimer = 0.0f;
	auto tStart = std::chrono::high_resolution_clock::now();
	gltfModelRenderingData.gltfModel.loadFromFile(gltfFilePath, device.get(), frameData.commandPools[0].get(), m_transferQueue->getHandle());
	createMaterialBuffer(gltfModelRenderingData);
	auto tFileLoad = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tStart).count();
	LOGD("Finished loading scene from {}; took {} ms", gltfFilePath, tFileLoad);

	// The deferred path indexes one combined material buffer, so the offset has to be the start of this model's
	// block in allGltfMaterials. createMaterialBuffer appended this model's materials just above.
	gltfModelRenderingData.materialBufferOffset = to_u32(allGltfMaterials.size() - gltfModelRenderingData.gltfModel.materials.size());

	gltfModelRenderingDataList.push_back(std::move(gltfModelRenderingData));
}

void MainApp::createObjInstance(const std::string &objFileName, glm::mat4 transform)
{
	const std::string objFilePath = defaultObjModelFilePath + objFileName;
	uint64_t objModelIndex = getObjModelIndex(objFilePath);
	ObjModelRenderingData &objModelRenderingData = objModelRenderingDataList[objModelIndex];

	ObjInstance instance;
	instance.transform = transform;
	instance.transformIT = glm::transpose(glm::inverse(transform));
	instance.objIndex = objModelIndex;
	instance.textureOffset = objModelRenderingData.txtOffset;

	VkBufferDeviceAddressInfo bufferDeviceAddressInfo = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO_KHR };
	bufferDeviceAddressInfo.buffer = objModelRenderingData.vertexBuffer->getHandle();
	instance.vertices = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);
	bufferDeviceAddressInfo.buffer = objModelRenderingData.indexBuffer->getHandle();
	instance.indices = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);
	bufferDeviceAddressInfo.buffer = objModelRenderingData.materialsBuffer->getHandle();
	instance.materials = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);
	bufferDeviceAddressInfo.buffer = objModelRenderingData.materialsIndexBuffer->getHandle();
	instance.materialIndices = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);

	objInstances.push_back(std::move(instance));
}

void MainApp::createGltfInstance(const std::string &gltfFileName, glm::mat4 transform)
{
	// We assume gltf models are in a folder that matches the names of the .gltf or .glb file
	std::size_t gltfModelFileNamePos = gltfFileName.find(".");
	std::string gltfModelFileName = gltfFileName.substr(0, gltfModelFileNamePos);
	const std::string gltfFilePath = defaultGltfModelFilePath + gltfModelFileName + "/" + gltfFileName;
	uint64_t gltfModelIndex = getGltfModelIndex(gltfFilePath);

	GltfInstance instance;
	instance.transform = transform;
	instance.modelIndex = gltfModelIndex;

	gltfInstances.push_back(std::move(instance));
}

void MainApp::createSceneLights()
{
	LightData l1;
	l1.type = 1;
	l1.intensity = 190.0f;
	l1.position = glm::vec3(-2.9f, 4.0f, 0.0f);
	l1.rotation = glm::vec2(75.0f, 40.0f);
	LightData l2;
	l2.position = glm::vec3(11.5f, 3.5f, 1.5f);
	l2.color = glm::vec3(1.0f, 0.2f, 0.0f);
	l2.rotation = glm::vec2(160.0f, 40.0f);
	sceneLights.emplace_back(std::move(l1));
	sceneLights.emplace_back(std::move(l2));

	if (sceneLights.size() > maxLightCount)
	{
		LOGEANDABORT("Lights in the scene exceed the maxLightCount of {}", maxLightCount);
	}

	rasterizationPushConstants.lightCount = static_cast<int>(sceneLights.size());
	raytracingPushConstants.lightCount = static_cast<int>(sceneLights.size());
}

void MainApp::loadModels()
{
	const std::vector<std::string> objModelFiles{
		"plane.obj",
		"Medieval_building.obj",
		"wuson.obj",
		"cube.obj",
		"monkey_smooth.obj"
		//"lost_empire.obj",
	};

	const std::vector<std::string> gltfModelFiles{
		"Bistro.glb",
		"DamagedHelmet.gltf",
		"MosquitoInAmber.glb",
		"WaterBottle.glb",
		"SciFiHelmet.gltf",
		"CesiumMan.glb",
		"AnimatedMorphCube.gltf"
	};

	// Load obj files
	std::set<std::string> existingModels;
	for (const std::string &objModelFile : objModelFiles)
	{
		std::string filePath = defaultObjModelFilePath + objModelFile;
		std::ifstream file(filePath);
		if (!file.good())
		{
			LOGE("{} does not exist!", objModelFile);
			std::abort();
		}

		if (existingModels.count(objModelFile) != 0)
		{
			LOGW("Duplicate obj models can not be loaded!");
		}
		else
		{
			existingModels.insert(objModelFile);
			loadObjModel(filePath);
		}
	}

	// Load gltf files
	existingModels.clear();
	for (const std::string &gltfModelFile : gltfModelFiles)
	{
		// We assume gltf models are in a folder that matches the names of the .gltf or .glb file
		std::size_t gltfModelFileNamePos = gltfModelFile.find(".");
		std::string gltfModelFileName = gltfModelFile.substr(0, gltfModelFileNamePos);
		std::string filePath = defaultGltfModelFilePath + gltfModelFileName + "/" + gltfModelFile;
		std::ifstream file(filePath);
		if (!file.good())
		{
			LOGE("{} does not exist!", gltfModelFile);
			std::abort();
		}

		if (existingModels.count(gltfModelFile) != 0)
		{
			LOGW("Duplicate gltf models can not be loaded!");
		}
		else
		{
			existingModels.insert(gltfModelFile);
			loadGltfModel(filePath);
		}
	}

#ifdef MULTI_THREAD
	// TODO: we need to set up separate threads to load the obj and gltf files above (eg. modelLoadThreads.push_back(std::thread(&MainApp::loadModel, this, modelFile)) and then run threads.join 
	for (auto &threads : modelLoadThreads)
	{
		threads.join();
	}
#endif
}

void MainApp::createSceneInstances()
{
	if (maxObjInstanceCount + maxGltfInstanceCount > device->getPhysicalDevice().getAccelerationStructureProperties().maxInstanceCount)
	{
		LOGEANDABORT("Max instance count is above the limit supported by the GPU");
	}

	// Specify obj instances
	// TODO: Raytracing crashes whenever the wuson object is not the third instance. Investigate why.
	// The sphere instance index is hardcoded in the animate.comp and in animateWusonInstances(), so when you add or remove an instance, that must be updated
	createObjInstance("Medieval_building.obj", glm::translate(glm::mat4{ 1.0 }, glm::vec3{ 15, 0,0 }));
	createObjInstance("Medieval_building.obj", glm::translate(glm::mat4{ 1.0 }, glm::vec3{ 5, 0,0 }));
	// All wuson instances are assumed to be one after another for the transformation matrix calculations
	createObjInstance("wuson.obj", glm::translate(glm::mat4{ 1.0 }, glm::vec3(1, 0, 3)));
	createObjInstance("wuson.obj", glm::translate(glm::mat4{ 1.0 }, glm::vec3(1, 0, 7)));
	createObjInstance("wuson.obj", glm::translate(glm::mat4{ 1.0 }, glm::vec3(1, 0, 10)));
	//createObjInstance("plane.obj", glm::translate(glm::mat4{ 1.0 }, glm::vec3(0, 0, 0)));
	//createObjInstance("monkey_smooth.obj", glm::translate(glm::mat4{ 1.0 }, glm::vec3(1, 0, 3)));
	//createObjInstance(lost_empire.obj", glm::translate(glm::mat4{ 1.0 }, glm::vec3{ 5,-10,0 }));

	// ALl particle instances are assumed to be grouped together
	computeParticlesPushConstants.startingIndex = static_cast<int>(objInstances.size());
	for (int i = 0; i < computeParticlesPushConstants.particleCount; ++i)
	{
		createObjInstance("cube.obj", glm::translate(glm::scale(glm::mat4{ 1.0 }, glm::vec3(0.2f, 0.2f, 0.2f)), glm::vec3(allParticleData[i].position.xyz)));
	}

	if (objInstances.size() > maxObjInstanceCount)
	{
		LOGEANDABORT("There are more obj instances than maxObjInstanceCount. You need to increase this value to support more obj instances");
	}

	// Specify gltf instances
	createGltfInstance("Bistro.glb", glm::mat4{ 1.0 });
	createGltfInstance("DamagedHelmet.gltf", glm::translate(glm::mat4{ 1.0 }, glm::vec3{ -2, 3, 0 }));
	createGltfInstance("MosquitoInAmber.glb", glm::translate(glm::mat4{ 1.0 }, glm::vec3{ -4, 3, 0 }));
	createGltfInstance("WaterBottle.glb", glm::translate(glm::scale(glm::mat4{ 1.0 }, glm::vec3(4.0)), glm::vec3{ -2, 2, 0 }));
	createGltfInstance("SciFiHelmet.gltf", glm::translate(glm::scale(glm::mat4{ 1.0 }, glm::vec3(2.0)), glm::vec3{ -2, 1, 0 }));
	createGltfInstance("CesiumMan.glb", glm::translate(glm::mat4{ 1.0 }, glm::vec3{ 0, 1, 8 }));
	createGltfInstance("AnimatedMorphCube.gltf", glm::translate(glm::mat4{ 1.0 }, glm::vec3{ 2.5f, 1.0f, 8.0f }));

	if (gltfInstances.size() > maxGltfInstanceCount)
	{
		LOGEANDABORT("There are more gltf instances than maxGltfInstanceCount. You need to increase this value to support more gltf instances");
	}
}

uint64_t MainApp::getObjModelIndex(const std::string &name)
{
	for (uint64_t i = 0; i < objModelRenderingDataList.size(); ++i)
	{
		if (objModelRenderingDataList[i].objFilePath.compare(name) == 0) return i;
	}

	LOGEANDABORT("Model {} not found", name);
}

uint64_t MainApp::getGltfModelIndex(const std::string &name)
{
	for (uint64_t i = 0; i < gltfModelRenderingDataList.size(); ++i)
	{
		if (gltfModelRenderingDataList[i].filePath.compare(name) == 0) return i;
	}

	LOGEANDABORT("Model {} not found", name);
}

void MainApp::initializeImGui()
{
	// Create descriptor pool for imgui
	std::vector<VkDescriptorPoolSize> poolSizes =
	{
		{ VK_DESCRIPTOR_TYPE_SAMPLER, 1000 },
		{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1000 },
		{ VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1000 },
		{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1000 },
		{ VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1000 },
		{ VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1000 },
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1000 },
		{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1000 },
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1000 },
		{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1000 },
		{ VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1000 }
	};
	imguiPool = std::make_unique<DescriptorPool>(*device, poolSizes, 1000 * 11, VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT);

	// Setup Dear ImGui context
	IMGUI_CHECKVERSION();
	ImGui::CreateContext();
	ImGuiIO &io = ImGui::GetIO(); (void)io;
	//io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;     // Enable Keyboard Controls
	//io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;      // Enable Gamepad Controls
	ImGui::StyleColorsClassic();

	// Initialize imgui for glfw
	ImGui_ImplGlfw_InitForVulkan(platform.getWindow().getHandle(), true);

	// Initialize imgui for Vulkan
	ImGui_ImplVulkan_InitInfo initInfo = {};
	initInfo.ApiVersion = VK_API_VERSION_1_4;
	initInfo.Instance = m_instance->getHandle();
	initInfo.PhysicalDevice = device->getPhysicalDevice().getHandle();
	initInfo.Device = device->getHandle();
	initInfo.QueueFamily = m_graphicsQueue->getFamilyIndex();
	initInfo.Queue = m_graphicsQueue->getHandle();
	initInfo.PipelineCache = VK_NULL_HANDLE;
	initInfo.DescriptorPool = imguiPool->getHandle();
	initInfo.PipelineInfoMain.RenderPass = postProcessUiRenderPass.renderPass->getHandle();
	initInfo.PipelineInfoMain.Subpass = 0u;
	initInfo.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
	initInfo.MinImageCount = swapchain->getProperties().imageCount;
	initInfo.ImageCount = swapchain->getProperties().imageCount;
	initInfo.Allocator = device->getAllocationCallbacks(); // TODO pass VMA here; figure out if this solution works
	initInfo.CheckVkResultFn = checkVkResult;

	ImGui_ImplVulkan_LoadFunctions(VK_API_VERSION_1_4, loadFunction);
	ImGui_ImplVulkan_Init(&initInfo);
}

void MainApp::resetFrameSinceViewChange()
{
	raytracingPushConstants.frameSinceViewChange = -1; // TODO remove
	taaPushConstants.frameSinceViewChange = -1;
}

void MainApp::createImageResourcesForFrames()
{
	VkExtent3D extent{ swapchain->getProperties().imageExtent.width, swapchain->getProperties().imageExtent.height, 1u };
	VkImageSubresourceRange subresourceRange = {};
	subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	subresourceRange.baseMipLevel = 0u;
	subresourceRange.levelCount = 1u;
	subresourceRange.baseArrayLayer = 0u;
	subresourceRange.layerCount = 1u;

	// Main scene color is an HDR rendering target: scene-referred linear float color, so lighting values
	// above 1 survive until the post-process resolve applies exposure and tone mapping. This is not HDR
	// display output; the swapchain remains SDR UNORM. The target is sampled by the resolve, written by
	// rasterization/deferred shading, and used as the storage image by the ray tracer.
	const VkFormat outputImageFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
	std::unique_ptr<Image> outputImage = std::make_unique<Image>(*device, outputImageFormat, extent, VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VMA_MEMORY_USAGE_GPU_ONLY);
	outputImageView = std::make_unique<ImageView>(std::move(outputImage), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, outputImageFormat);

	// LDR, display-referred output of the post processing pass. This is copied to the swapchain and, before the
	// UI is composited, to the history image.
	VkFormat postProcessImageFormat = swapchain->getProperties().surfaceFormat.format;
	std::unique_ptr<Image> postProcessImage = std::make_unique<Image>(*device, postProcessImageFormat, extent, VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VMA_MEMORY_USAGE_GPU_ONLY);
	postProcessImageView = std::make_unique<ImageView>(std::move(postProcessImage), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, postProcessImageFormat);

	// Previous frame's resolved color, reprojected by the TAA resolve
	VkFormat historyImageFormat = swapchain->getProperties().surfaceFormat.format;
	std::unique_ptr<Image> historyImage = std::make_unique<Image>(*device, historyImageFormat, extent, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_GPU_ONLY);
	historyImageView = std::make_unique<ImageView>(std::move(historyImage), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, historyImageFormat);

	// Screen space motion vectors. The format has to be signed and floating point: motion vectors are regularly
	// negative, and an unorm target would clamp the negative half of the range away.
	VkFormat velocityImageFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
	std::unique_ptr<Image> velocityImage = std::make_unique<Image>(*device, velocityImageFormat, extent, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VMA_MEMORY_USAGE_GPU_ONLY);
	velocityImageView = std::make_unique<ImageView>(std::move(velocityImage), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, velocityImageFormat);

	// Images required for deferred rendering
	VkFormat positionImageFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
	std::unique_ptr<Image> positionImage = std::make_unique<Image>(*device, positionImageFormat, extent, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VMA_MEMORY_USAGE_GPU_ONLY);
	positionImageView = std::make_unique<ImageView>(std::move(positionImage), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, positionImageFormat);

	VkFormat normalImageFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
	std::unique_ptr<Image> normalImage = std::make_unique<Image>(*device, normalImageFormat, extent, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VMA_MEMORY_USAGE_GPU_ONLY);
	normalImageView = std::make_unique<ImageView>(std::move(normalImage), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, normalImageFormat);

	VkFormat uv0ImageFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
	std::unique_ptr<Image> uv0Image = std::make_unique<Image>(*device, uv0ImageFormat, extent, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VMA_MEMORY_USAGE_GPU_ONLY);
	uv0ImageView = std::make_unique<ImageView>(std::move(uv0Image), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, uv0ImageFormat);

	VkFormat uv1ImageFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
	std::unique_ptr<Image> uv1Image = std::make_unique<Image>(*device, uv1ImageFormat, extent, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VMA_MEMORY_USAGE_GPU_ONLY);
	uv1ImageView = std::make_unique<ImageView>(std::move(uv1Image), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, uv1ImageFormat);

	VkFormat color0ImageFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
	std::unique_ptr<Image> color0Image = std::make_unique<Image>(*device, color0ImageFormat, extent, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VMA_MEMORY_USAGE_GPU_ONLY);
	color0ImageView = std::make_unique<ImageView>(std::move(color0Image), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, color0ImageFormat);

	VkFormat materialIndexImageFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
	std::unique_ptr<Image> materialIndexImage = std::make_unique<Image>(*device, materialIndexImageFormat, extent, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT, VMA_MEMORY_USAGE_GPU_ONLY);
	materialIndexImageView = std::make_unique<ImageView>(std::move(materialIndexImage), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, materialIndexImageFormat);

	// Set debug markers
	setDebugUtilsObjectName(device->getHandle(), outputImageView->getImage()->getHandle(), "outputImage");
	setDebugUtilsObjectName(device->getHandle(), outputImageView->getHandle(), "outputImageView");
	setDebugUtilsObjectName(device->getHandle(), postProcessImageView->getImage()->getHandle(), "postProcessImage");
	setDebugUtilsObjectName(device->getHandle(), postProcessImageView->getHandle(), "postProcessImageView");
	setDebugUtilsObjectName(device->getHandle(), historyImageView->getImage()->getHandle(), "historyImage");
	setDebugUtilsObjectName(device->getHandle(), historyImageView->getHandle(), "historyImageView");
	setDebugUtilsObjectName(device->getHandle(), velocityImageView->getImage()->getHandle(), "velocityImage");
	setDebugUtilsObjectName(device->getHandle(), velocityImageView->getHandle(), "velocityImageView");
	setDebugUtilsObjectName(device->getHandle(), positionImageView->getImage()->getHandle(), "positionImage");
	setDebugUtilsObjectName(device->getHandle(), positionImageView->getHandle(), "positionImageView");
	setDebugUtilsObjectName(device->getHandle(), normalImageView->getImage()->getHandle(), "normalImage");
	setDebugUtilsObjectName(device->getHandle(), normalImageView->getHandle(), "normalImageView");
	setDebugUtilsObjectName(device->getHandle(), uv0ImageView->getImage()->getHandle(), "uv0Image");
	setDebugUtilsObjectName(device->getHandle(), uv0ImageView->getHandle(), "uv0ImageView");
	setDebugUtilsObjectName(device->getHandle(), uv1ImageView->getImage()->getHandle(), "uv1Image");
	setDebugUtilsObjectName(device->getHandle(), uv1ImageView->getHandle(), "uv1ImageView");
	setDebugUtilsObjectName(device->getHandle(), color0ImageView->getImage()->getHandle(), "color0Image");
	setDebugUtilsObjectName(device->getHandle(), color0ImageView->getHandle(), "color0ImageView");
	setDebugUtilsObjectName(device->getHandle(), materialIndexImageView->getImage()->getHandle(), "materialIndexImage");
	setDebugUtilsObjectName(device->getHandle(), materialIndexImageView->getHandle(), "materialIndexImageView");

	// Create memory barriers for layout transition
	VkImageMemoryBarrier2 transitionOutputImageLayoutBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	transitionOutputImageLayoutBarrier.pNext = nullptr;
	transitionOutputImageLayoutBarrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE; // No synchronization required on initial setup
	transitionOutputImageLayoutBarrier.srcAccessMask = VK_ACCESS_2_NONE;
	transitionOutputImageLayoutBarrier.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
	transitionOutputImageLayoutBarrier.dstAccessMask = VK_ACCESS_2_NONE;
	transitionOutputImageLayoutBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	transitionOutputImageLayoutBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
	transitionOutputImageLayoutBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionOutputImageLayoutBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionOutputImageLayoutBarrier.image = outputImageView->getImage()->getHandle();
	transitionOutputImageLayoutBarrier.subresourceRange = subresourceRange;

	VkImageMemoryBarrier2 transitionCopyOutputImageLayoutBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	transitionCopyOutputImageLayoutBarrier.pNext = nullptr;
	transitionCopyOutputImageLayoutBarrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE; // No synchronization required on initial setup
	transitionCopyOutputImageLayoutBarrier.srcAccessMask = VK_ACCESS_2_NONE;
	transitionCopyOutputImageLayoutBarrier.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
	transitionCopyOutputImageLayoutBarrier.dstAccessMask = VK_ACCESS_2_NONE;
	transitionCopyOutputImageLayoutBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	transitionCopyOutputImageLayoutBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
	transitionCopyOutputImageLayoutBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionCopyOutputImageLayoutBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionCopyOutputImageLayoutBarrier.image = postProcessImageView->getImage()->getHandle();
	transitionCopyOutputImageLayoutBarrier.subresourceRange = subresourceRange;

	VkImageMemoryBarrier2 transitionHistoryImageLayoutBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	transitionHistoryImageLayoutBarrier.pNext = nullptr;
	transitionHistoryImageLayoutBarrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE; // No synchronization required on initial setup
	transitionHistoryImageLayoutBarrier.srcAccessMask = VK_ACCESS_2_NONE;
	transitionHistoryImageLayoutBarrier.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
	transitionHistoryImageLayoutBarrier.dstAccessMask = VK_ACCESS_2_NONE;
	transitionHistoryImageLayoutBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	transitionHistoryImageLayoutBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
	transitionHistoryImageLayoutBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionHistoryImageLayoutBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionHistoryImageLayoutBarrier.image = historyImageView->getImage()->getHandle();
	transitionHistoryImageLayoutBarrier.subresourceRange = subresourceRange;

	VkImageMemoryBarrier2 transitionVelocityImageLayoutBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	transitionVelocityImageLayoutBarrier.pNext = nullptr;
	transitionVelocityImageLayoutBarrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE; // No synchronization required on initial setup
	transitionVelocityImageLayoutBarrier.srcAccessMask = VK_ACCESS_2_NONE;
	transitionVelocityImageLayoutBarrier.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
	transitionVelocityImageLayoutBarrier.dstAccessMask = VK_ACCESS_2_NONE;
	transitionVelocityImageLayoutBarrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	transitionVelocityImageLayoutBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
	transitionVelocityImageLayoutBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionVelocityImageLayoutBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	transitionVelocityImageLayoutBarrier.image = velocityImageView->getImage()->getHandle();
	transitionVelocityImageLayoutBarrier.subresourceRange = subresourceRange;

	std::vector<VkImageMemoryBarrier2> imageTransitionMemoryBarriers;
	imageTransitionMemoryBarriers.push_back(transitionOutputImageLayoutBarrier);
	imageTransitionMemoryBarriers.push_back(transitionCopyOutputImageLayoutBarrier);
	imageTransitionMemoryBarriers.push_back(transitionHistoryImageLayoutBarrier);
	imageTransitionMemoryBarriers.push_back(transitionVelocityImageLayoutBarrier);

	VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dependencyInfo.pNext = nullptr;
	dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
	dependencyInfo.memoryBarrierCount = 0u;
	dependencyInfo.pMemoryBarriers = nullptr;
	dependencyInfo.bufferMemoryBarrierCount = 0u;
	dependencyInfo.pBufferMemoryBarriers = nullptr;
	dependencyInfo.imageMemoryBarrierCount = to_u32(imageTransitionMemoryBarriers.size());
	dependencyInfo.pImageMemoryBarriers = imageTransitionMemoryBarriers.data();

	std::unique_ptr<CommandBuffer> commandBuffer = std::make_unique<CommandBuffer>(*frameData.commandPools[currentFrame], VK_COMMAND_BUFFER_LEVEL_PRIMARY);
	commandBuffer->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);
	vkCmdPipelineBarrier2KHR(commandBuffer->getHandle(), &dependencyInfo);
	commandBuffer->end();

	VkCommandBufferSubmitInfo commandBufferSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	commandBufferSubmitInfo.pNext = nullptr;
	commandBufferSubmitInfo.commandBuffer = commandBuffer->getHandle();
	commandBufferSubmitInfo.deviceMask = 0u;
	VkSubmitInfo2 submitInfo = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	submitInfo.pNext = nullptr;
	submitInfo.flags = 0u;
	submitInfo.waitSemaphoreInfoCount = 0u;
	submitInfo.pWaitSemaphoreInfos = nullptr;
	submitInfo.commandBufferInfoCount = 1u;
	submitInfo.pCommandBufferInfos = &commandBufferSubmitInfo;
	submitInfo.signalSemaphoreInfoCount = 0u;
	submitInfo.pSignalSemaphoreInfos = nullptr;

	VK_CHECK(vkQueueSubmit2KHR(m_graphicsQueue->getHandle(), 1u, &submitInfo, VK_NULL_HANDLE));
	// TODO evaluate whether we can reduce the number of vkQueueWaitIdle and have just one at the end of the setup phrase before the main rendering loop begins
	vkQueueWaitIdle(m_graphicsQueue->getHandle());
}

// Convert an OBJ model into the ray tracing geometry used to build the BLAS
BlasInput MainApp::objectToVkGeometryKHR(size_t objModelIndex)
{
	VkBufferDeviceAddressInfo bufferDeviceAddressInfo = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
	bufferDeviceAddressInfo.buffer = objModelRenderingDataList[objModelIndex].vertexBuffer->getHandle();
	// We can take advantage of the fact that position is the first member of Vertex
	VkDeviceAddress vertexAddress = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);
	bufferDeviceAddressInfo.buffer = objModelRenderingDataList[objModelIndex].indexBuffer->getHandle();
	VkDeviceAddress indexAddress = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);

	uint32_t maxPrimitiveCount = objModelRenderingDataList[objModelIndex].indicesCount / 3;

	// Describe buffer as array of VertexObj.
	// VertexObj starts with a tightly packed vec3 position, so the geometry is described as R32G32B32_SFLOAT with the full vertex stride;
	// VK_FORMAT_R32G32B32A32_SFLOAT is not supported for acceleration structure vertex buffers on all vendors
	VkAccelerationStructureGeometryTrianglesDataKHR triangles{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR };
	triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;  // vec3 vertex position data.
	triangles.vertexData.deviceAddress = vertexAddress;
	triangles.vertexStride = sizeof(VertexObj);
	// Describe index data (32-bit unsigned int)
	triangles.indexType = VK_INDEX_TYPE_UINT32;
	triangles.indexData.deviceAddress = indexAddress;
	// Indicate identity transform by setting transformData to null device pointer.
	//triangles.transformData = {};
	triangles.maxVertex = objModelRenderingDataList[objModelIndex].verticesCount;

	// Identify the above data as containing opaque triangles.
	VkAccelerationStructureGeometryKHR asGeometry{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
	asGeometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
	asGeometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
	asGeometry.geometry.triangles = triangles;

	// The entire array will be used to build the BLAS.
	VkAccelerationStructureBuildRangeInfoKHR offset;
	offset.firstVertex = 0;
	offset.primitiveCount = maxPrimitiveCount;
	offset.primitiveOffset = 0;
	offset.transformOffset = 0;

	// Our blas is made from only one geometry, but could be made of many geometries
	BlasInput blasInput;
	blasInput.asGeometry.emplace_back(asGeometry);
	blasInput.asBuildRangeInfo.emplace_back(offset);

	return blasInput;
}

BlasInput MainApp::gltfNodeToVkGeometryKHR(uint32_t gltfModelIndex, vulkr::gltf::Node *node, VkDeviceAddress vertexAddress)
{
	GltfModelRenderingData &modelData = gltfModelRenderingDataList[gltfModelIndex];

	VkBufferDeviceAddressInfo bufferDeviceAddressInfo{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
	VkDeviceAddress indexAddress{ 0 };
	if (modelData.gltfModel.indexBuffer)
	{
		bufferDeviceAddressInfo.buffer = modelData.gltfModel.indexBuffer->getHandle();
		indexAddress = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);
	}

	BlasInput blasInput;
	blasInput.asGeometry.reserve(node->mesh->primitives.size());
	blasInput.asBuildRangeInfo.reserve(node->mesh->primitives.size());

	for (vulkr::gltf::Primitive *primitive : node->mesh->primitives)
	{
		const uint32_t primitiveCount = primitive->hasIndices ? primitive->indexCount / 3u : primitive->vertexCount / 3u;
		if (primitiveCount == 0u)
		{
			continue;
		}

		VkAccelerationStructureGeometryTrianglesDataKHR triangles{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR };
		triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT; // SceneAsset::Vertex starts with a vec3 position
		triangles.vertexData.deviceAddress = vertexAddress;
		triangles.vertexStride = sizeof(vulkr::gltf::SceneAsset::Vertex);
		triangles.maxVertex = modelData.gltfModel.vertexCount;
		if (primitive->hasIndices)
		{
			triangles.indexType = VK_INDEX_TYPE_UINT32;
			triangles.indexData.deviceAddress = indexAddress;
		}
		else
		{
			triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
		}

		VkAccelerationStructureGeometryKHR asGeometry{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
		asGeometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
		// Alpha-masked primitives must invoke the any-hit shader; everything else stays opaque
		asGeometry.flags = primitive->material.alphaMode == vulkr::gltf::Material::ALPHAMODE_MASK ? 0 : VK_GEOMETRY_OPAQUE_BIT_KHR;
		asGeometry.geometry.triangles = triangles;

		VkAccelerationStructureBuildRangeInfoKHR offset{};
		offset.primitiveCount = primitiveCount;
		offset.primitiveOffset = primitive->hasIndices ? primitive->firstIndex * static_cast<uint32_t>(sizeof(uint32_t)) : 0u;
		offset.firstVertex = primitive->hasIndices ? 0u : primitive->firstVertex;
		offset.transformOffset = 0u;

		GltfRtPrimitive primitiveData{};
		primitiveData.vertices = vertexAddress;
		primitiveData.indices = indexAddress;
		primitiveData.materialIndex = static_cast<int32_t>(modelData.materialBufferOffset + primitive->material.index);
		primitiveData.firstIndex = static_cast<int32_t>(primitive->firstIndex);
		primitiveData.firstVertex = static_cast<int32_t>(primitive->firstVertex);
		primitiveData.indexed = primitive->hasIndices ? 1 : 0;
		const vulkr::gltf::Texture *baseColorTexture = primitive->material.pbrWorkflows.specularGlossiness
			? primitive->material.extension.diffuseTexture
			: primitive->material.baseColorTexture;
		primitiveData.baseColorTextureSet = baseColorTexture ? static_cast<int32_t>(primitive->material.texCoordSets.baseColor) : -1;
		primitiveData.doubleSided = primitive->material.doubleSided ? 1 : 0;
		m_gltfPrimitiveData.emplace_back(primitiveData);

		blasInput.asGeometry.emplace_back(asGeometry);
		blasInput.asBuildRangeInfo.emplace_back(offset);
	}

	return blasInput;
}

bool MainApp::gltfNodeNeedsDeformation(const vulkr::gltf::Node *node) const
{
	if (node->skin != nullptr)
	{
		return true;
	}

	if (node->mesh != nullptr)
	{
		for (const vulkr::gltf::Primitive *primitive : node->mesh->primitives)
		{
			if (primitive->morphInfo.w > 0u)
			{
				return true;
			}
		}
	}

	return false;
}

void MainApp::updateGltfRtDeformation()
{
	for (GltfDynamicMesh &dynamicMesh : m_gltfDynamicMeshes)
	{
		vulkr::gltf::SceneAsset &model = gltfModelRenderingDataList[dynamicMesh.modelIndex].gltfModel;
		vulkr::gltf::Node *node = dynamicMesh.node;
		vulkr::gltf::Mesh *mesh = node->mesh;

		std::vector<vulkr::gltf::SceneAsset::Vertex> &deformed = dynamicMesh.deformedVertices;
		std::copy(model.cpuVertices.begin(), model.cpuVertices.end(), deformed.begin());

		// Morph targets first, matching the raster vertex shader
		for (const vulkr::gltf::Primitive *primitive : mesh->primitives)
		{
			const uint32_t targetCount = primitive->morphInfo.w;
			if (targetCount == 0u)
			{
				continue;
			}

			const uint32_t targetBase = primitive->morphInfo.x;
			const uint32_t targetStride = primitive->morphInfo.y;
			const uint32_t firstVertex = primitive->morphInfo.z;

			for (uint32_t vertexIndex = 0; vertexIndex < primitive->vertexCount; ++vertexIndex)
			{
				vulkr::gltf::SceneAsset::Vertex &vertex = deformed[firstVertex + vertexIndex];
				for (uint32_t target = 0; target < targetCount; ++target)
				{
					const float weight = mesh->uniformBlock.morphWeights[target >> 2u][target & 3u];
					if (weight == 0.0f)
					{
						continue;
					}

					const vulkr::gltf::MorphTargetVertex &targetVertex = model.cpuMorphTargets[targetBase + target * targetStride + vertexIndex];
					vertex.pos += glm::vec3(targetVertex.position) * weight;
					vertex.normal += glm::vec3(targetVertex.normal) * weight;
				}
			}
		}

		// Then skinning. The mesh's joint matrices already map into node-local space, so the TLAS
		// instance transform still applies the node's world transform.
		const uint32_t jointCount = std::min<uint32_t>(mesh->uniformBlock.jointcount, MAX_NUM_JOINTS);
		if (node->skin != nullptr && jointCount > 0u)
		{
			std::array<glm::mat3, MAX_NUM_JOINTS> jointNormalMatrices;
			for (uint32_t joint = 0; joint < jointCount; ++joint)
			{
				jointNormalMatrices[joint] = glm::transpose(glm::inverse(glm::mat3(mesh->uniformBlock.jointMatrix[joint])));
			}

			for (const vulkr::gltf::Primitive *primitive : mesh->primitives)
			{
				for (uint32_t vertexIndex = 0; vertexIndex < primitive->vertexCount; ++vertexIndex)
				{
					vulkr::gltf::SceneAsset::Vertex &vertex = deformed[primitive->firstVertex + vertexIndex];
					glm::mat4 skinMatrix(0.0f);
					glm::mat3 skinNormalMatrix(0.0f);
					for (uint32_t influence = 0; influence < 4u; ++influence)
					{
						const uint32_t joint = vertex.joint0[influence];
						const float weight = vertex.weight0[influence];
						if (weight == 0.0f || joint >= jointCount)
						{
							continue;
						}

						skinMatrix += mesh->uniformBlock.jointMatrix[joint] * weight;
						skinNormalMatrix += jointNormalMatrices[joint] * weight;
					}

					vertex.pos = glm::vec3(skinMatrix * glm::vec4(vertex.pos, 1.0f));
					vertex.normal = skinNormalMatrix * vertex.normal;
				}
			}
		}

		dynamicMesh.vertexBuffer->update(reinterpret_cast<const uint8_t *>(deformed.data()), deformed.size() * sizeof(vulkr::gltf::SceneAsset::Vertex));
	}
}

void MainApp::recordGltfBlasRefits(VkCommandBuffer commandBuffer)
{
	if (m_gltfDynamicMeshes.empty() || m_gltfDynamicScratchBuffer == nullptr)
	{
		return;
	}

	// The deformed vertices were written from the host above; make them visible to the build
	VkMemoryBarrier2 hostToBuildBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
	hostToBuildBarrier.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
	hostToBuildBarrier.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT;
	hostToBuildBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
	hostToBuildBarrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;

	VkDependencyInfo hostDependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	hostDependencyInfo.pNext = nullptr;
	hostDependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
	hostDependencyInfo.memoryBarrierCount = 1u;
	hostDependencyInfo.pMemoryBarriers = &hostToBuildBarrier;
	hostDependencyInfo.bufferMemoryBarrierCount = 0u;
	hostDependencyInfo.pBufferMemoryBarriers = nullptr;
	hostDependencyInfo.imageMemoryBarrierCount = 0u;
	hostDependencyInfo.pImageMemoryBarriers = nullptr;

	vkCmdPipelineBarrier2KHR(commandBuffer, &hostDependencyInfo);

	VkBufferDeviceAddressInfo scratchAddressInfo{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
	scratchAddressInfo.buffer = m_gltfDynamicScratchBuffer->getHandle();
	const VkDeviceAddress scratchAddress = vkGetBufferDeviceAddress(device->getHandle(), &scratchAddressInfo);

	for (size_t dynamicIndex = 0; dynamicIndex < m_gltfDynamicMeshes.size(); ++dynamicIndex)
	{
		GltfDynamicMesh &dynamicMesh = m_gltfDynamicMeshes[dynamicIndex];
		BlasEntry &blas = m_blas[dynamicMesh.blasIndex];

		VkAccelerationStructureBuildGeometryInfoKHR buildInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
		buildInfo.flags = blas.flags;
		buildInfo.geometryCount = to_u32(blas.input.asGeometry.size());
		buildInfo.pGeometries = blas.input.asGeometry.data();
		buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
		buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
		buildInfo.srcAccelerationStructure = blas.accelerationStructure->accelerationStuctureKHR;
		buildInfo.dstAccelerationStructure = blas.accelerationStructure->accelerationStuctureKHR;
		buildInfo.scratchData.deviceAddress = scratchAddress;

		vkCmdBuildAccelerationStructuresKHR(commandBuffer, 1u, &buildInfo, dynamicMesh.buildRangeOffsets.data());

		// All refits reuse one scratch buffer; the last one also has to be visible to the TLAS build
		const bool isLast = dynamicIndex + 1u == m_gltfDynamicMeshes.size();
		VkMemoryBarrier2 buildBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
		buildBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
		buildBarrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
		buildBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
		buildBarrier.dstAccessMask = isLast ? VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR : VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;

		VkDependencyInfo buildDependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		buildDependencyInfo.pNext = nullptr;
		buildDependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
		buildDependencyInfo.memoryBarrierCount = 1u;
		buildDependencyInfo.pMemoryBarriers = &buildBarrier;
		buildDependencyInfo.bufferMemoryBarrierCount = 0u;
		buildDependencyInfo.pBufferMemoryBarriers = nullptr;
		buildDependencyInfo.imageMemoryBarrierCount = 0u;
		buildDependencyInfo.pImageMemoryBarriers = nullptr;

		vkCmdPipelineBarrier2KHR(commandBuffer, &buildDependencyInfo);
	}
}

std::unique_ptr<AccelerationStructure> MainApp::createAccelerationStructure(VkAccelerationStructureCreateInfoKHR &accelerationStructureInfo)
{
	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = accelerationStructureInfo.size;
	bufferInfo.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

	std::unique_ptr<AccelerationStructure> newAccelerationStructure = std::make_unique<AccelerationStructure>(*device);
	newAccelerationStructure->buffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo); // Allocating the buffer to hold the acceleration structure
	accelerationStructureInfo.buffer = newAccelerationStructure->buffer->getHandle();

	// Create the acceleration structure
	vkCreateAccelerationStructureKHR(device->getHandle(), &accelerationStructureInfo, nullptr, &newAccelerationStructure->accelerationStuctureKHR);

	return std::move(newAccelerationStructure);
}


void MainApp::buildBlas()
{
	// TODO: enable compaction
	VkBuildAccelerationStructureFlagsKHR buildAccelerationStructureFlags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR/* | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR */;

	std::vector<BlasInput> blasInputs;
	blasInputs.reserve(objModelRenderingDataList.size());
	for (uint32_t i = 0; i < objModelRenderingDataList.size(); ++i)
	{
		BlasInput blasInput = objectToVkGeometryKHR(i);
		blasInputs.emplace_back(blasInput); // We could add more geometry in each BLAS, but we add only one for now
	}

	// One BLAS per glTF node mesh. Its geometries follow the node's primitive order so that the
	// closest-hit shader can resolve gl_GeometryIndexEXT through m_gltfPrimitiveData.
	m_gltfBlasEntries.clear();
	m_gltfPrimitiveData.clear();
	m_gltfDynamicMeshes.clear();
	m_gltfDynamicScratchBuffer.reset();
	for (uint32_t modelIndex = 0; modelIndex < gltfModelRenderingDataList.size(); ++modelIndex)
	{
		vulkr::gltf::SceneAsset &model = gltfModelRenderingDataList[modelIndex].gltfModel;

		VkBufferDeviceAddressInfo baseVertexAddressInfo{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
		baseVertexAddressInfo.buffer = model.vertexBuffer->getHandle();
		const VkDeviceAddress baseVertexAddress = vkGetBufferDeviceAddress(device->getHandle(), &baseVertexAddressInfo);

		std::vector<vulkr::gltf::Node *> pendingNodes(model.nodes.rbegin(), model.nodes.rend());
		while (!pendingNodes.empty())
		{
			vulkr::gltf::Node *node = pendingNodes.back();
			pendingNodes.pop_back();
			for (auto it = node->children.rbegin(); it != node->children.rend(); ++it)
			{
				pendingNodes.push_back(*it);
			}

			if (node->mesh == nullptr || node->mesh->primitives.empty())
			{
				continue;
			}

			bool hasGeometry = false;
			for (const vulkr::gltf::Primitive *primitive : node->mesh->primitives)
			{
				if ((primitive->hasIndices ? primitive->indexCount : primitive->vertexCount) >= 3u)
				{
					hasGeometry = true;
					break;
				}
			}
			if (!hasGeometry)
			{
				continue;
			}

			const bool needsDeformation = gltfNodeNeedsDeformation(node);
			VkDeviceAddress nodeVertexAddress = baseVertexAddress;
			if (needsDeformation)
			{
				if (model.cpuVertices.empty())
				{
					LOGEANDABORT("glTF model {} needs CPU vertex data for ray traced deformation, but none was retained", gltfModelRenderingDataList[modelIndex].filePath);
				}

				const VkDeviceSize dynamicVertexBufferSize = model.vertexCount * sizeof(vulkr::gltf::SceneAsset::Vertex);

				VkBufferCreateInfo dynamicBufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
				dynamicBufferInfo.size = dynamicVertexBufferSize;
				dynamicBufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
				dynamicBufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

				VmaAllocationCreateInfo dynamicMemoryInfo{};
				dynamicMemoryInfo.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;

				GltfDynamicMesh dynamicMesh{};
				dynamicMesh.modelIndex = modelIndex;
				dynamicMesh.blasIndex = to_u32(blasInputs.size());
				dynamicMesh.node = node;
				dynamicMesh.vertexBuffer = std::make_unique<Buffer>(*device, dynamicBufferInfo, dynamicMemoryInfo);
				dynamicMesh.vertexBuffer->update(reinterpret_cast<const uint8_t *>(model.cpuVertices.data()), static_cast<size_t>(dynamicVertexBufferSize));
				dynamicMesh.deformedVertices = model.cpuVertices;

				VkBufferDeviceAddressInfo dynamicVertexAddressInfo{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
				dynamicVertexAddressInfo.buffer = dynamicMesh.vertexBuffer->getHandle();
				dynamicMesh.vertexAddress = vkGetBufferDeviceAddress(device->getHandle(), &dynamicVertexAddressInfo);
				nodeVertexAddress = dynamicMesh.vertexAddress;

				m_gltfDynamicMeshes.emplace_back(std::move(dynamicMesh));
			}

			const uint32_t primitiveBase = to_u32(m_gltfPrimitiveData.size());
			BlasInput blasInput = gltfNodeToVkGeometryKHR(modelIndex, node, nodeVertexAddress);
			if (blasInput.asGeometry.empty())
			{
				if (needsDeformation)
				{
					m_gltfDynamicMeshes.pop_back();
				}
				continue;
			}

			GltfBlasEntry entry{};
			entry.modelIndex = modelIndex;
			entry.blasIndex = to_u32(blasInputs.size());
			entry.primitiveBase = primitiveBase;
			entry.node = node;
			m_gltfBlasEntries.emplace_back(entry);
			blasInputs.emplace_back(std::move(blasInput));
		}
	}

	m_blas = std::vector<BlasEntry>(blasInputs.begin(), blasInputs.end());
	uint32_t blasCount = to_u32(m_blas.size());

	// Only deformed BLASes may be refitted every frame
	std::vector<VkBuildAccelerationStructureFlagsKHR> blasBuildFlags(blasCount, buildAccelerationStructureFlags);
	for (GltfDynamicMesh &dynamicMesh : m_gltfDynamicMeshes)
	{
		blasBuildFlags[dynamicMesh.blasIndex] |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;

		BlasEntry &blas = m_blas[dynamicMesh.blasIndex];
		dynamicMesh.buildRangeOffsets.resize(blas.input.asBuildRangeInfo.size());
		for (size_t i = 0; i < blas.input.asBuildRangeInfo.size(); ++i)
		{
			dynamicMesh.buildRangeOffsets[i] = &blas.input.asBuildRangeInfo[i];
		}
	}

	// Preparing the build information array for the acceleration build command.
	// This is mostly just a fancy pointer to the user-passed arrays of VkAccelerationStructureGeometryKHR.
	// dstAccelerationStructure will be filled later once we allocated the acceleration structures.
	std::vector<VkAccelerationStructureBuildGeometryInfoKHR> buildInfos(blasCount);
	for (uint32_t idx = 0; idx < blasCount; idx++)
	{
		buildInfos[idx].sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
		buildInfos[idx].flags = blasBuildFlags[idx];
		buildInfos[idx].geometryCount = (uint32_t)m_blas[idx].input.asGeometry.size();
		buildInfos[idx].pGeometries = m_blas[idx].input.asGeometry.data();
		buildInfos[idx].mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
		buildInfos[idx].type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
		buildInfos[idx].srcAccelerationStructure = VK_NULL_HANDLE;
	}

	// Finding sizes to create acceleration structures and scratch
	// Keep the largest scratch buffer size, to use only one scratch for all build
	VkDeviceSize              maxScratch{ 0ull };          // Largest scratch buffer for our BLAS
	std::vector<VkDeviceSize> originalSizes(blasCount);  // use for stats

	for (size_t idx = 0; idx < blasCount; idx++)
	{
		// Query both the size of the finished acceleration structure and the  amount of scratch memory
		// needed (both written to sizeInfo). The `vkGetAccelerationStructureBuildSizesKHR` function
		// computes the worst case memory requirements based on the user-reported max number of
		// primitives. Later, compaction can fix this potential inefficiency.
		std::vector<uint32_t> maxPrimCount(m_blas[idx].input.asBuildRangeInfo.size());
		for (auto tt = 0; tt < m_blas[idx].input.asBuildRangeInfo.size(); tt++)
			maxPrimCount[tt] = m_blas[idx].input.asBuildRangeInfo[tt].primitiveCount;  // Number of primitives/triangles
		VkAccelerationStructureBuildSizesInfoKHR sizeInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
		vkGetAccelerationStructureBuildSizesKHR(device->getHandle(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &buildInfos[idx],
			maxPrimCount.data(), &sizeInfo);

		// Create acceleration structure object. Not yet bound to memory.
		VkAccelerationStructureCreateInfoKHR createInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR };
		createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
		createInfo.size = sizeInfo.accelerationStructureSize;  // Will be used to allocate memory.

		// Actual allocation of buffer and acceleration structure. Note: This relies on createInfo.offset == 0
		// and fills in createInfo.buffer with the buffer allocated to store the BLAS. The underlying
		// vkCreateAccelerationStructureKHR call then consumes the buffer value.
		m_blas[idx].accelerationStructure = createAccelerationStructure(createInfo);

		setDebugUtilsObjectName(device->getHandle(), m_blas[idx].accelerationStructure->accelerationStuctureKHR, std::string("BLAS Acceleration Structure #" + std::to_string(idx)));
		setDebugUtilsObjectName(device->getHandle(), m_blas[idx].accelerationStructure->buffer->getHandle(), std::string("BLAS Acceleration Structure Buffer #" + std::to_string(idx)));
		buildInfos[idx].dstAccelerationStructure = m_blas[idx].accelerationStructure->accelerationStuctureKHR;  // Setting the where the build lands

		// Keeping info
		m_blas[idx].flags = blasBuildFlags[idx];
		m_blas[idx].buildScratchSize = sizeInfo.buildScratchSize;
		maxScratch = std::max(maxScratch, sizeInfo.buildScratchSize);

		// Stats - Original size
		originalSizes[idx] = sizeInfo.accelerationStructureSize;
	}

	// Persistent scratch for the per-frame refits of deformed glTF BLASes
	if (!m_gltfDynamicMeshes.empty())
	{
		VkDeviceSize dynamicScratchSize = 0ull;
		for (const GltfDynamicMesh &dynamicMesh : m_gltfDynamicMeshes)
		{
			dynamicScratchSize = std::max(dynamicScratchSize, m_blas[dynamicMesh.blasIndex].buildScratchSize);
		}

		if (dynamicScratchSize > 0ull)
		{
			VkBufferCreateInfo dynamicScratchInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
			dynamicScratchInfo.size = dynamicScratchSize;
			dynamicScratchInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
			dynamicScratchInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

			VmaAllocationCreateInfo dynamicScratchMemoryInfo{};
			dynamicScratchMemoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

			m_gltfDynamicScratchBuffer = std::make_unique<Buffer>(*device, dynamicScratchInfo, dynamicScratchMemoryInfo,
				device->getPhysicalDevice().getAccelerationStructureProperties().minAccelerationStructureScratchOffsetAlignment);
			setDebugUtilsObjectName(device->getHandle(), m_gltfDynamicScratchBuffer->getHandle(), "glTF Dynamic BLAS Scratch");
		}
	}

	// Allocate the scratch buffers holding the temporary data of the
	// acceleration structure builder
	VkBufferCreateInfo bufferCreateInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferCreateInfo.size = maxScratch;
	bufferCreateInfo.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
	bufferCreateInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

	std::unique_ptr<Buffer> scratchBuffer = std::make_unique<Buffer>(*device, bufferCreateInfo, memoryInfo, device->getPhysicalDevice().getAccelerationStructureProperties().minAccelerationStructureScratchOffsetAlignment);

	VkBufferDeviceAddressInfo bufferDeviceAddressInfo{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
	bufferDeviceAddressInfo.buffer = scratchBuffer->getHandle();
	VkDeviceAddress scratchAddress = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);

	// Is compaction requested?
	bool doCompaction = (buildAccelerationStructureFlags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR)
		== VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;

	LOGD("Acceleration structure compaction is {}", doCompaction ? "enabled" : "disabled");

	// Allocate a query pool for storing the needed size for every BLAS compaction.
	VkQueryPoolCreateInfo qpci{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
	qpci.queryCount = blasCount;
	qpci.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
	VkQueryPool queryPool;
	vkCreateQueryPool(device->getHandle(), &qpci, nullptr, &queryPool);
	vkResetQueryPool(device->getHandle(), queryPool, 0, blasCount);

	// Allocate a command pool for queue of given queue index.
	// To avoid timeout, record and submit one command buffer per AS build.
	CommandPool asCommandPool(*device, m_graphicsQueue->getFamilyIndex(), VK_COMMAND_POOL_CREATE_TRANSIENT_BIT);
	std::vector<std::shared_ptr<CommandBuffer>> allCmdBufs;
	allCmdBufs.reserve(blasCount);

	// Building the acceleration structures
	for (uint32_t idx = 0; idx < blasCount; idx++)
	{
		BlasEntry &blas = m_blas[idx];
		std::shared_ptr<CommandBuffer> cmdBuf = std::make_shared<CommandBuffer>(asCommandPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
		allCmdBufs.push_back(cmdBuf);
		cmdBuf->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);

		// All build are using the same scratch buffer
		buildInfos[idx].scratchData.deviceAddress = scratchAddress;

		// Convert user vector of offsets to vector of pointer-to-offset. This defines which (sub)section of the vertex/index arrays will be built into the BLAS.
		std::vector<const VkAccelerationStructureBuildRangeInfoKHR *> pBuildOffset(blas.input.asBuildRangeInfo.size());
		for (size_t infoIdx = 0; infoIdx < blas.input.asBuildRangeInfo.size(); infoIdx++)
			pBuildOffset[infoIdx] = &blas.input.asBuildRangeInfo[infoIdx];

		// Deformed glTF vertices were written from the host before this submission
		if ((blas.flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) != 0)
		{
			VkMemoryBarrier2 hostToBuildBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
			hostToBuildBarrier.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
			hostToBuildBarrier.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT;
			hostToBuildBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
			hostToBuildBarrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;

			VkDependencyInfo hostDependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
			hostDependencyInfo.pNext = nullptr;
			hostDependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
			hostDependencyInfo.memoryBarrierCount = 1u;
			hostDependencyInfo.pMemoryBarriers = &hostToBuildBarrier;
			hostDependencyInfo.bufferMemoryBarrierCount = 0u;
			hostDependencyInfo.pBufferMemoryBarriers = nullptr;
			hostDependencyInfo.imageMemoryBarrierCount = 0u;
			hostDependencyInfo.pImageMemoryBarriers = nullptr;

			vkCmdPipelineBarrier2KHR(cmdBuf->getHandle(), &hostDependencyInfo);
		}

		// Building the AS
		vkCmdBuildAccelerationStructuresKHR(cmdBuf->getHandle(), 1, &buildInfos[idx], pBuildOffset.data());

		// Since the scratch buffer is reused across builds, we need a barrier to ensure one build is finished before starting the next one.
		// The next build writes to the scratch buffer, so the destination access is a write, not a read
		VkMemoryBarrier2 memoryBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
		memoryBarrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
		memoryBarrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
		memoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
		memoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;

		VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dependencyInfo.pNext = nullptr;
		dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
		dependencyInfo.memoryBarrierCount = 1u;
		dependencyInfo.pMemoryBarriers = &memoryBarrier;
		dependencyInfo.bufferMemoryBarrierCount = 0u;
		dependencyInfo.pBufferMemoryBarriers = nullptr;
		dependencyInfo.imageMemoryBarrierCount = 0u;
		dependencyInfo.pImageMemoryBarriers = nullptr;

		vkCmdPipelineBarrier2KHR(cmdBuf->getHandle(), &dependencyInfo);

		// Write compacted size to query number idx.
		if (doCompaction)
		{
			vkCmdWriteAccelerationStructuresPropertiesKHR(
				cmdBuf->getHandle(), 1, &blas.accelerationStructure->accelerationStuctureKHR,
				VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, queryPool, idx
			);
		}
	}

	// submit and wait
	std::vector<VkCommandBufferSubmitInfo> commandBufferSubmitInfos;
	for (uint32_t idx = 0; idx < allCmdBufs.size(); idx++)
	{
		allCmdBufs[idx]->end();

		VkCommandBufferSubmitInfo commandBufferSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
		commandBufferSubmitInfo.pNext = nullptr;
		commandBufferSubmitInfo.commandBuffer = allCmdBufs[idx]->getHandle();
		commandBufferSubmitInfo.deviceMask = 0u;

		commandBufferSubmitInfos.push_back(commandBufferSubmitInfo);
	}

	VkSubmitInfo2 submitInfo = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	submitInfo.pNext = nullptr;
	submitInfo.waitSemaphoreInfoCount = 0u;
	submitInfo.pWaitSemaphoreInfos = nullptr;
	submitInfo.commandBufferInfoCount = to_u32(commandBufferSubmitInfos.size());
	submitInfo.pCommandBufferInfos = commandBufferSubmitInfos.data();
	submitInfo.signalSemaphoreInfoCount = 0u;
	submitInfo.pSignalSemaphoreInfos = nullptr;

	VK_CHECK(vkQueueSubmit2KHR(m_graphicsQueue->getHandle(), 1u, &submitInfo, VK_NULL_HANDLE));
	vkQueueWaitIdle(m_graphicsQueue->getHandle());
	allCmdBufs.clear();

	// Compacting all BLAS
	if (doCompaction)
	{
		std::shared_ptr<CommandBuffer> cmdBuf = std::make_shared<CommandBuffer>(asCommandPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);

		// Get the size result back
		std::vector<VkDeviceSize> compactSizes(blasCount);
		vkGetQueryPoolResults(device->getHandle(), queryPool, 0, (uint32_t)compactSizes.size(), compactSizes.size() * sizeof(VkDeviceSize),
			compactSizes.data(), sizeof(VkDeviceSize), VK_QUERY_RESULT_WAIT_BIT);


		// Compacting
		uint32_t statTotalOriSize{ 0u }, statTotalCompactSize{ 0u };
		for (uint32_t idx = 0; idx < blasCount; idx++)
		{
			// LOGD("Reducing %i, from %d to %d \n", i, originalSizes[i], compactSizes[i]);
			statTotalOriSize += (uint32_t)originalSizes[idx];
			statTotalCompactSize += (uint32_t)compactSizes[idx];

			// Creating a compact version of the AS
			VkAccelerationStructureCreateInfoKHR asCreateInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR };
			asCreateInfo.size = compactSizes[idx];
			asCreateInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
			std::unique_ptr<AccelerationStructure> as = createAccelerationStructure(asCreateInfo);

			// Copy the original BLAS to a compact version
			VkCopyAccelerationStructureInfoKHR copyInfo{ VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR };
			copyInfo.src = m_blas[idx].accelerationStructure->accelerationStuctureKHR;
			copyInfo.dst = as->accelerationStuctureKHR;
			copyInfo.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
			vkCmdCopyAccelerationStructureKHR(cmdBuf->getHandle(), &copyInfo);
			// Clean up AS
			vkDestroyAccelerationStructureKHR(device->getHandle(), m_blas[idx].accelerationStructure->accelerationStuctureKHR, nullptr);
			m_blas[idx].accelerationStructure.reset();
			m_blas[idx].accelerationStructure = std::move(as);

			setDebugUtilsObjectName(device->getHandle(), m_blas[idx].accelerationStructure->accelerationStuctureKHR, std::string("BLAS Acceleration Structure #" + std::to_string(idx)));
			setDebugUtilsObjectName(device->getHandle(), m_blas[idx].accelerationStructure->buffer->getHandle(), std::string("BLAS Acceleration Structure Buffer #" + std::to_string(idx)));
		}

		// submitandwaitidle
		cmdBuf->end();

		VkCommandBufferSubmitInfo commandBufferSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
		commandBufferSubmitInfo.pNext = nullptr;
		commandBufferSubmitInfo.commandBuffer = cmdBuf->getHandle();
		commandBufferSubmitInfo.deviceMask = 0u;

		VkSubmitInfo2 submitInfo = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
		submitInfo.pNext = nullptr;
		submitInfo.waitSemaphoreInfoCount = 0u;
		submitInfo.pWaitSemaphoreInfos = nullptr;
		submitInfo.commandBufferInfoCount = 1u;
		submitInfo.pCommandBufferInfos = &commandBufferSubmitInfo;
		submitInfo.signalSemaphoreInfoCount = 0u;
		submitInfo.pSignalSemaphoreInfos = nullptr;
		VK_CHECK(vkQueueSubmit2KHR(m_graphicsQueue->getHandle(), 1u, &submitInfo, VK_NULL_HANDLE));
		vkQueueWaitIdle(m_graphicsQueue->getHandle());

		LOGD(
			"RT BLAS: reducing from: %u to: %u = %u (%2.2f%s smaller) \n",
			statTotalOriSize,
			statTotalCompactSize,
			statTotalOriSize - statTotalCompactSize,
			(statTotalOriSize - statTotalCompactSize) / float(statTotalOriSize) * 100.f, "%%"
		);
	}

	vkDestroyQueryPool(device->getHandle(), queryPool, nullptr);
}

void MainApp::buildTlas(bool update)
{
	// Cannot call buildTlas twice except to update.
	if (m_tlas != nullptr && !update)
	{
		LOGEANDABORT("Cannot call buildTlas twice except to update");
	}

	if (m_tlas == nullptr)
	{
		m_tlas = std::make_unique<Tlas>();
	}

	if (update)
	{
		// The previous frame may still be tracing against these buffers and BLASes, so wait for the
		// device to drain before rewriting them.
		device->waitIdle();
		updateGltfRtDeformation();

		// Refresh every instance transform. OBJ instances are read back from the instance SSBO because the
		// particle compute pass and the Wuson animation update it; glTF node transforms come from the
		// animation-updated node hierarchy.
		void *mappedData = objInstanceBuffer->map();
		ObjInstance *objectSSBO = static_cast<ObjInstance *>(mappedData);
		for (size_t i = 0; i < m_tlasInstanceSources.size(); ++i)
		{
			const TlasInstanceSource &source = m_tlasInstanceSources[i];
			const glm::mat4 transform = source.isGltf
				? gltfInstances[source.instanceIndex].transform * source.node->mesh->uniformBlock.matrix
				: objectSSBO[source.instanceIndex].transform;
			m_accelerationStructureInstances[i].transform = toTransformMatrixKHR(transform);
		}
		objInstanceBuffer->unmap();
		objInstanceBuffer->flush();
	}
	else
	{
		// First time creation. The instance custom index selects an RtInstance record; the shader uses it to
		// distinguish OBJ instances (which resolve through objectBuffer) from glTF node meshes (which resolve
		// their primitives through m_gltfPrimitiveData).
		m_accelerationStructureInstances.clear();
		m_rtInstances.clear();
		m_tlasInstanceSources.clear();

		const size_t totalInstanceCount = objInstances.size() + gltfInstances.size() * m_gltfBlasEntries.size();
		m_accelerationStructureInstances.reserve(totalInstanceCount);
		m_rtInstances.reserve(totalInstanceCount);
		m_tlasInstanceSources.reserve(totalInstanceCount);

		const auto addInstance = [&](const glm::mat4 &transform, uint32_t blasIndex, RtInstance rtInstance, TlasInstanceSource source)
		{
			VkAccelerationStructureInstanceKHR accelerationStructureInstance{};
			accelerationStructureInstance.transform = toTransformMatrixKHR(transform); // Position of the instance
			accelerationStructureInstance.instanceCustomIndex = to_u32(m_rtInstances.size()); // gl_InstanceCustomIndexEXT
			accelerationStructureInstance.mask = 0xFF;
			accelerationStructureInstance.instanceShaderBindingTableRecordOffset = 0; // We will use the same hit group for all objects
			accelerationStructureInstance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
			accelerationStructureInstance.accelerationStructureReference = getBlasDeviceAddress(blasIndex);

			m_rtInstances.emplace_back(rtInstance);
			m_accelerationStructureInstances.emplace_back(accelerationStructureInstance);
			m_tlasInstanceSources.emplace_back(source);
		};

		for (size_t i = 0; i < objInstances.size(); ++i)
		{
			RtInstance rtInstance{};
			rtInstance.kind = 0;
			rtInstance.dataIndex = to_u32(i);

			TlasInstanceSource source{};
			source.isGltf = false;
			source.instanceIndex = to_u32(i);
			source.node = nullptr;

			addInstance(objInstances[i].transform, to_u32(objInstances[i].objIndex), rtInstance, source);
		}

		for (size_t instanceIndex = 0; instanceIndex < gltfInstances.size(); ++instanceIndex)
		{
			const uint64_t modelIndex = gltfInstances[instanceIndex].modelIndex;
			for (const GltfBlasEntry &entry : m_gltfBlasEntries)
			{
				if (entry.modelIndex != modelIndex)
				{
					continue;
				}

				RtInstance rtInstance{};
				rtInstance.kind = 1;
				rtInstance.dataIndex = to_u32(entry.primitiveBase);

				TlasInstanceSource source{};
				source.isGltf = true;
				source.instanceIndex = to_u32(instanceIndex);
				source.node = entry.node;

				addInstance(gltfInstances[instanceIndex].transform * entry.node->mesh->uniformBlock.matrix, entry.blasIndex, rtInstance, source);
			}
		}

		m_buildAccelerationStructureFlags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
	}

	CommandPool asCommandPool(*device, m_graphicsQueue->getFamilyIndex(), VK_COMMAND_POOL_CREATE_TRANSIENT_BIT);
	std::shared_ptr<CommandBuffer> cmdBuf = std::make_shared<CommandBuffer>(asCommandPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
	cmdBuf->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);

	if (update)
	{
		recordGltfBlasRefits(cmdBuf->getHandle());
	}

	m_tlas->flags = m_buildAccelerationStructureFlags;

	// Create a buffer holding the actual instance data for use by the AS builder
	VkDeviceSize instanceDescsSizeInBytes{ m_accelerationStructureInstances.size() * sizeof(VkAccelerationStructureInstanceKHR) };

	// Allocate the instance buffer and copy its contents from host to device memory
	if (update)
	{
		m_instBuffer.reset();
	}

	VkDeviceSize bufferSize{ sizeof(VkAccelerationStructureInstanceKHR) * m_accelerationStructureInstances.size() };
	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = bufferSize;
	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;
	std::unique_ptr<Buffer> stagingBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);
	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
	memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

	m_instBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo, 16u); // As per validation layer, alignment should be at least 16 bytes when geometry.instances.arrayOfPointers is VK_FALSE
	void *mappedData = stagingBuffer->map();
	memcpy(mappedData, m_accelerationStructureInstances.data(), static_cast<size_t>(bufferSize));
	stagingBuffer->unmap();
	stagingBuffer->flush();
	copyBufferToBuffer(*stagingBuffer, *m_instBuffer, bufferSize);
	setDebugUtilsObjectName(device->getHandle(), m_instBuffer->getHandle(), "Instance Buffer");
	VkBufferDeviceAddressInfo bufferDeviceAddressInfo{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
	bufferDeviceAddressInfo.buffer = m_instBuffer->getHandle();
	VkDeviceAddress instanceAddress = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);

	// Make sure the copy of the instance buffer are copied before triggering the acceleration structure build
	VkMemoryBarrier2 memoryBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
	memoryBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
	memoryBarrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
	memoryBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
	memoryBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;

	VkDependencyInfo dependencyInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dependencyInfo.pNext = nullptr;
	dependencyInfo.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
	dependencyInfo.memoryBarrierCount = 1u;
	dependencyInfo.pMemoryBarriers = &memoryBarrier;
	dependencyInfo.bufferMemoryBarrierCount = 0u;
	dependencyInfo.pBufferMemoryBarriers = nullptr;
	dependencyInfo.imageMemoryBarrierCount = 0u;
	dependencyInfo.pImageMemoryBarriers = nullptr;

	vkCmdPipelineBarrier2KHR(cmdBuf->getHandle(), &dependencyInfo);

	// Create VkAccelerationStructureGeometryInstancesDataKHR; this wraps a device pointer to the above uploaded instances.
	VkAccelerationStructureGeometryInstancesDataKHR instancesVk{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR };
	instancesVk.arrayOfPointers = VK_FALSE;
	instancesVk.data.deviceAddress = instanceAddress;

	// Put the above into a VkAccelerationStructureGeometryKHR. We need to put the instances struct in a union and label it as instance data.
	VkAccelerationStructureGeometryKHR topASGeometry{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
	topASGeometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
	topASGeometry.geometry.instances = instancesVk;

	// Find sizes
	VkAccelerationStructureBuildGeometryInfoKHR buildInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
	buildInfo.flags = m_buildAccelerationStructureFlags;
	buildInfo.geometryCount = 1;
	buildInfo.pGeometries = &topASGeometry;
	buildInfo.mode = update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
	buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
	buildInfo.srcAccelerationStructure = VK_NULL_HANDLE;

	uint32_t instancesCount = to_u32(m_accelerationStructureInstances.size());
	VkAccelerationStructureBuildSizesInfoKHR sizeInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
	vkGetAccelerationStructureBuildSizesKHR(device->getHandle(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &buildInfo, &instancesCount, &sizeInfo);

	// Create TLAS
	if (!update)
	{
		VkAccelerationStructureCreateInfoKHR accelerationStructureCreateInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR };
		accelerationStructureCreateInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
		accelerationStructureCreateInfo.size = sizeInfo.accelerationStructureSize;

		m_tlas->accelerationStructure = createAccelerationStructure(accelerationStructureCreateInfo);
		setDebugUtilsObjectName(device->getHandle(), m_tlas->accelerationStructure->accelerationStuctureKHR, "TLAS");
	}

	// Allocate the scratch memory
	VkBufferCreateInfo bufferCreateInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferCreateInfo.size = sizeInfo.buildScratchSize;
	bufferCreateInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
	bufferCreateInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

	std::unique_ptr<Buffer> scratchBuffer = std::make_unique<Buffer>(*device, bufferCreateInfo, memoryInfo, device->getPhysicalDevice().getAccelerationStructureProperties().minAccelerationStructureScratchOffsetAlignment);
	bufferDeviceAddressInfo.buffer = scratchBuffer->getHandle();
	VkDeviceAddress scratchAddress = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);

	// Update build information
	buildInfo.srcAccelerationStructure = update ? m_tlas->accelerationStructure->accelerationStuctureKHR : VK_NULL_HANDLE;
	buildInfo.dstAccelerationStructure = m_tlas->accelerationStructure->accelerationStuctureKHR;
	buildInfo.scratchData.deviceAddress = scratchAddress;

	// Build Offsets info: n instances
	VkAccelerationStructureBuildRangeInfoKHR        buildOffsetInfo{ instancesCount, 0, 0, 0 };
	const VkAccelerationStructureBuildRangeInfoKHR *pBuildOffsetInfo = &buildOffsetInfo;

	// Build the TLAS
	vkCmdBuildAccelerationStructuresKHR(cmdBuf->getHandle(), 1, &buildInfo, &pBuildOffsetInfo);

	// submitandwaitidle
	cmdBuf->end();

	VkCommandBufferSubmitInfo commandBufferSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	commandBufferSubmitInfo.pNext = nullptr;
	commandBufferSubmitInfo.commandBuffer = cmdBuf->getHandle();
	commandBufferSubmitInfo.deviceMask = 0u;

	VkSubmitInfo2 submitInfo = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	submitInfo.pNext = nullptr;
	submitInfo.waitSemaphoreInfoCount = 0u;
	submitInfo.pWaitSemaphoreInfos = nullptr;
	submitInfo.commandBufferInfoCount = 1u;
	submitInfo.pCommandBufferInfos = &commandBufferSubmitInfo;
	submitInfo.signalSemaphoreInfoCount = 0u;
	submitInfo.pSignalSemaphoreInfos = nullptr;

	VK_CHECK(vkQueueSubmit2KHR(m_graphicsQueue->getHandle(), 1u, &submitInfo, VK_NULL_HANDLE));
	vkQueueWaitIdle(m_graphicsQueue->getHandle());
}

void MainApp::createRaytracingInstanceBuffers()
{
	const auto createStorageBuffer = [&](const void *data, VkDeviceSize dataSize, const std::string &debugName)
	{
		const VkDeviceSize bufferSize = std::max<VkDeviceSize>(dataSize, 1ull);

		VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		bufferInfo.size = bufferSize;
		bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
		bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

		VmaAllocationCreateInfo memoryInfo{};
		memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

		std::unique_ptr<Buffer> stagingBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);
		void *mappedData = stagingBuffer->map();
		if (dataSize > 0ull)
		{
			memcpy(mappedData, data, static_cast<size_t>(dataSize));
		}
		stagingBuffer->unmap();
		stagingBuffer->flush();

		bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
		memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

		std::unique_ptr<Buffer> buffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);
		copyBufferToBuffer(*stagingBuffer, *buffer, bufferSize);
		setDebugUtilsObjectName(device->getHandle(), buffer->getHandle(), debugName);
		return buffer;
	};

	m_rtInstanceBuffer = createStorageBuffer(m_rtInstances.data(), m_rtInstances.size() * sizeof(RtInstance), "RtInstanceBuffer");
	m_gltfPrimitiveBuffer = createStorageBuffer(m_gltfPrimitiveData.data(), m_gltfPrimitiveData.size() * sizeof(GltfRtPrimitive), "GltfRtPrimitiveBuffer");
}

VkDeviceAddress MainApp::getBlasDeviceAddress(uint64_t blasId)
{
	if (blasId >= m_blas.size()) LOGEANDABORT("Invalid blasId");
	VkAccelerationStructureDeviceAddressInfoKHR addressInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR };
	addressInfo.accelerationStructure = m_blas[blasId].accelerationStructure->accelerationStuctureKHR;
	return vkGetAccelerationStructureDeviceAddressKHR(device->getHandle(), &addressInfo);
}

void MainApp::createRaytracingDescriptorPool()
{
	// A single descriptor set is shared by all frames in flight: the TLAS handle and the output image view it
	// holds only change when the acceleration structures or the swapchain are rebuilt, never per frame
	std::vector<VkDescriptorPoolSize> poolSizes
	{
		{ VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1u },
		{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u },
		{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2u },
	};

	m_rtDescPool = std::make_unique<DescriptorPool>(*device, poolSizes, 1u, 0);
}

void MainApp::createRaytracingDescriptorLayout()
{
	VkDescriptorSetLayoutBinding tlasLayoutBinding{};
	tlasLayoutBinding.binding = 0u;
	tlasLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
	tlasLayoutBinding.descriptorCount = 1u;
	tlasLayoutBinding.stageFlags = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
	tlasLayoutBinding.pImmutableSamplers = nullptr; // Optional

	VkDescriptorSetLayoutBinding outputImageLayoutBinding{};
	outputImageLayoutBinding.binding = 1u;
	outputImageLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
	outputImageLayoutBinding.descriptorCount = 1u;
	outputImageLayoutBinding.stageFlags = VK_SHADER_STAGE_RAYGEN_BIT_KHR;
	outputImageLayoutBinding.pImmutableSamplers = nullptr; // Optional

	VkDescriptorSetLayoutBinding rtInstanceLayoutBinding{};
	rtInstanceLayoutBinding.binding = 2u;
	rtInstanceLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	rtInstanceLayoutBinding.descriptorCount = 1u;
	rtInstanceLayoutBinding.stageFlags = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
	rtInstanceLayoutBinding.pImmutableSamplers = nullptr;

	VkDescriptorSetLayoutBinding gltfPrimitiveLayoutBinding{};
	gltfPrimitiveLayoutBinding.binding = 3u;
	gltfPrimitiveLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	gltfPrimitiveLayoutBinding.descriptorCount = 1u;
	gltfPrimitiveLayoutBinding.stageFlags = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
	gltfPrimitiveLayoutBinding.pImmutableSamplers = nullptr;

	std::vector<VkDescriptorSetLayoutBinding> rtDescriptorSetLayoutBindings;
	rtDescriptorSetLayoutBindings.push_back(tlasLayoutBinding);
	rtDescriptorSetLayoutBindings.push_back(outputImageLayoutBinding);
	rtDescriptorSetLayoutBindings.push_back(rtInstanceLayoutBinding);
	rtDescriptorSetLayoutBindings.push_back(gltfPrimitiveLayoutBinding);

	m_rtDescSetLayout = std::make_unique<DescriptorSetLayout>(*device, rtDescriptorSetLayoutBindings);
}

void MainApp::createRaytracingDescriptorSets()
{
	VkDescriptorSetAllocateInfo allocateInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	allocateInfo.descriptorPool = m_rtDescPool->getHandle();
	allocateInfo.descriptorSetCount = 1u;
	allocateInfo.pSetLayouts = &m_rtDescSetLayout->getHandle();

	raytracingDescriptorSet = std::make_unique<DescriptorSet>(*device, allocateInfo);
	setDebugUtilsObjectName(device->getHandle(), raytracingDescriptorSet->getHandle(), "rtDescriptorSet");

	VkWriteDescriptorSetAccelerationStructureKHR descASInfo{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR };
	descASInfo.accelerationStructureCount = 1u;
	descASInfo.pAccelerationStructures = &m_tlas->accelerationStructure->accelerationStuctureKHR;

	VkWriteDescriptorSet writeAccelerationStructure{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	writeAccelerationStructure.dstSet = raytracingDescriptorSet->getHandle();
	writeAccelerationStructure.dstBinding = 0u;
	writeAccelerationStructure.dstArrayElement = 0u;
	writeAccelerationStructure.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
	writeAccelerationStructure.descriptorCount = 1u;
	writeAccelerationStructure.pNext = &descASInfo;

	VkDescriptorImageInfo outputImageInfo{};
	outputImageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
	outputImageInfo.imageView = outputImageView->getHandle();
	outputImageInfo.sampler = {};

	VkWriteDescriptorSet writeOutputImage{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	writeOutputImage.dstSet = raytracingDescriptorSet->getHandle();
	writeOutputImage.dstBinding = 1u;
	writeOutputImage.dstArrayElement = 0u;
	writeOutputImage.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
	writeOutputImage.descriptorCount = 1u;
	writeOutputImage.pImageInfo = &outputImageInfo;

	VkDescriptorBufferInfo rtInstanceBufferInfo{};
	rtInstanceBufferInfo.buffer = m_rtInstanceBuffer->getHandle();
	rtInstanceBufferInfo.offset = 0ull;
	rtInstanceBufferInfo.range = std::max<VkDeviceSize>(m_rtInstances.size() * sizeof(RtInstance), sizeof(RtInstance));

	VkWriteDescriptorSet writeRtInstanceBuffer{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	writeRtInstanceBuffer.dstSet = raytracingDescriptorSet->getHandle();
	writeRtInstanceBuffer.dstBinding = 2u;
	writeRtInstanceBuffer.dstArrayElement = 0u;
	writeRtInstanceBuffer.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	writeRtInstanceBuffer.descriptorCount = 1u;
	writeRtInstanceBuffer.pBufferInfo = &rtInstanceBufferInfo;

	VkDescriptorBufferInfo gltfPrimitiveBufferInfo{};
	gltfPrimitiveBufferInfo.buffer = m_gltfPrimitiveBuffer->getHandle();
	gltfPrimitiveBufferInfo.offset = 0ull;
	gltfPrimitiveBufferInfo.range = std::max<VkDeviceSize>(m_gltfPrimitiveData.size() * sizeof(GltfRtPrimitive), sizeof(GltfRtPrimitive));

	VkWriteDescriptorSet writeGltfPrimitiveBuffer{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	writeGltfPrimitiveBuffer.dstSet = raytracingDescriptorSet->getHandle();
	writeGltfPrimitiveBuffer.dstBinding = 3u;
	writeGltfPrimitiveBuffer.dstArrayElement = 0u;
	writeGltfPrimitiveBuffer.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	writeGltfPrimitiveBuffer.descriptorCount = 1u;
	writeGltfPrimitiveBuffer.pBufferInfo = &gltfPrimitiveBufferInfo;

	std::array<VkWriteDescriptorSet, 4> writeToDescriptorSets{ writeAccelerationStructure, writeOutputImage, writeRtInstanceBuffer, writeGltfPrimitiveBuffer };
	vkUpdateDescriptorSets(device->getHandle(), to_u32(writeToDescriptorSets.size()), writeToDescriptorSets.data(), 0, nullptr);
}

// Writes the output image to the descriptor set, Required when changing resolution
void MainApp::updateRaytracingDescriptorSet()
{
	VkDescriptorImageInfo outputImageInfo{};
	outputImageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
	outputImageInfo.imageView = outputImageView->getHandle();
	outputImageInfo.sampler = {};

	VkWriteDescriptorSet writeOutputImage{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	writeOutputImage.dstSet = raytracingDescriptorSet->getHandle();
	writeOutputImage.dstBinding = 1u;
	writeOutputImage.dstArrayElement = 0u;
	writeOutputImage.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
	writeOutputImage.descriptorCount = 1u;
	writeOutputImage.pImageInfo = &outputImageInfo;
	writeOutputImage.pBufferInfo = nullptr;
	writeOutputImage.pTexelBufferView = nullptr;

	vkUpdateDescriptorSets(device->getHandle(), 1, &writeOutputImage, 0, nullptr);
}

// Pipeline for the ray tracer: raygen, miss, shadow miss, closest hit and any hit
void MainApp::createRaytracingPipeline()
{
	std::shared_ptr<ShaderSource> rayGenShader = std::make_shared<ShaderSource>("ray_tracing/raytrace.rgen.spv");
	std::shared_ptr<ShaderSource> rayMissShader = std::make_shared<ShaderSource>("ray_tracing/raytrace.rmiss.spv");
	std::shared_ptr<ShaderSource> rayShadowMissShader = std::make_shared<ShaderSource>("ray_tracing/raytraceShadow.rmiss.spv");
	std::shared_ptr<ShaderSource> rayClosestHitShader = std::make_shared<ShaderSource>("ray_tracing/raytrace.rchit.spv");
	std::shared_ptr<ShaderSource> rayAnyHitShader = std::make_shared<ShaderSource>("ray_tracing/raytrace.rahit.spv");

	struct SpecializationData
	{
		uint32_t maxLightCount;
		uint32_t totalMaterialCount;
	} specializationData;
	const VkSpecializationMapEntry entries[] =
	{
		{ 0u, offsetof(SpecializationData, maxLightCount), sizeof(uint32_t) },
		{ 1u, offsetof(SpecializationData, totalMaterialCount), sizeof(uint32_t) }
	};
	specializationData.maxLightCount = maxLightCount;
	specializationData.totalMaterialCount = to_u32(allGltfMaterials.size());

	VkSpecializationInfo rayGenSpecializationInfo;
	rayGenSpecializationInfo.mapEntryCount = 0;
	rayGenSpecializationInfo.dataSize = 0;
	VkSpecializationInfo rayMissSpecializationInfo;
	rayMissSpecializationInfo.mapEntryCount = 0;
	rayMissSpecializationInfo.dataSize = 0;
	VkSpecializationInfo rayShadowMissSpecializationInfo;
	rayShadowMissSpecializationInfo.mapEntryCount = 0;
	rayShadowMissSpecializationInfo.dataSize = 0;
	VkSpecializationInfo rayClosestHitSpecializationInfo =
	{
		2u,
		entries,
		to_u32(sizeof(SpecializationData)),
		&specializationData
	};
	// The any-hit shader only declares totalMaterialCount (constant_id = 1)
	VkSpecializationInfo rayAnyHitSpecializationInfo =
	{
		1u,
		&entries[1],
		to_u32(sizeof(SpecializationData)),
		&specializationData
	};

	std::vector<ShaderModule> raytracingShaderModules;
	raytracingShaderModules.emplace_back(*device, VK_SHADER_STAGE_RAYGEN_BIT_KHR, rayGenSpecializationInfo, rayGenShader);
	raytracingShaderModules.emplace_back(*device, VK_SHADER_STAGE_MISS_BIT_KHR, rayMissSpecializationInfo, rayMissShader);
	raytracingShaderModules.emplace_back(*device, VK_SHADER_STAGE_MISS_BIT_KHR, rayShadowMissSpecializationInfo, rayShadowMissShader);
	raytracingShaderModules.emplace_back(*device, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, rayClosestHitSpecializationInfo, rayClosestHitShader);
	raytracingShaderModules.emplace_back(*device, VK_SHADER_STAGE_ANY_HIT_BIT_KHR, rayAnyHitSpecializationInfo, rayAnyHitShader);

	// Shader groups
	enum StageIndices
	{
		eRaygen,
		eMiss,
		eMissShadow,
		eClosestHit,
		eAnyHit,
		eShaderGroupCount
	};

	std::vector<VkRayTracingShaderGroupCreateInfoKHR> rtShaderGroups;
	VkRayTracingShaderGroupCreateInfoKHR group{ VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR };
	group.anyHitShader = VK_SHADER_UNUSED_KHR;
	group.closestHitShader = VK_SHADER_UNUSED_KHR;
	group.generalShader = VK_SHADER_UNUSED_KHR;
	group.intersectionShader = VK_SHADER_UNUSED_KHR;

	// Raygen
	group.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
	group.generalShader = eRaygen;
	rtShaderGroups.push_back(group);

	// Miss
	group.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
	group.generalShader = eMiss;
	rtShaderGroups.push_back(group);

	// Shadow Miss
	group.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
	group.generalShader = eMissShadow;
	rtShaderGroups.push_back(group);

	// Closest hit + any hit (any hit alpha-tests masked glTF geometry)
	group.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
	group.generalShader = VK_SHADER_UNUSED_KHR;
	group.closestHitShader = eClosestHit;
	group.anyHitShader = eAnyHit;
	rtShaderGroups.push_back(group);

	VkPushConstantRange pushConstantRange{ VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR, 0, sizeof(LightData) };

	std::vector<VkDescriptorSetLayout> rtDescSetLayouts = {
		m_rtDescSetLayout->getHandle(),
		globalDescriptorSetLayout->getHandle(),
		objectDescriptorSetLayout->getHandle(),
		textureDescriptorSetLayout->getHandle(),
		allGltfMaterialSamplersDescriptorSetLayout->getHandle(),
		gltfMaterialDescriptorSetLayout->getHandle()
	};

	std::vector<VkPushConstantRange> pushConstantRangeHandles{ pushConstantRange };
	std::unique_ptr<RayTracingPipelineState> rayTracingPipelineState = std::make_unique<RayTracingPipelineState>(
		std::make_unique<PipelineLayout>(*device, raytracingShaderModules, rtDescSetLayouts, pushConstantRangeHandles), rtShaderGroups
	);
	std::unique_ptr<RayTracingPipeline> rayTracingPipeline = std::make_unique<RayTracingPipeline>(*device, *rayTracingPipelineState, nullptr);

	pipelines.rayTracing.pipelineState = std::move(rayTracingPipelineState);
	pipelines.rayTracing.pipeline = std::move(rayTracingPipeline);
}

// Creating the Shader Binding Table (SBT)
void MainApp::createRaytracingShaderBindingTable()
{
	RayTracingPipelineState *rayTracingPipelineState = dynamic_cast<RayTracingPipelineState *>(pipelines.rayTracing.pipelineState.get());
	uint32_t groupCount = to_u32(rayTracingPipelineState->getRayTracingShaderGroups().size());  // raygen, 2 miss, 1 hit group (closest + any hit)
	uint32_t groupHandleSize = device->getPhysicalDevice().getRayTracingPipelineProperties().shaderGroupHandleSize; // Size of a program identifier
	// Compute the actual size needed per SBT entry (round-up to alignment needed).
	uint32_t groupSizeAligned = align_up(groupHandleSize, device->getPhysicalDevice().getRayTracingPipelineProperties().shaderGroupBaseAlignment);
	// Bytes needed for the SBT.
	VkDeviceSize sbtSize = groupCount * groupSizeAligned;

	// Fetch all the shader handles used in the pipeline. This is opaque data so we store it in a vector of bytes. The order of handles follow the stage entry.
	std::vector<uint8_t> shaderHandleStorage(sbtSize);
	VK_CHECK(vkGetRayTracingShaderGroupHandlesKHR(device->getHandle(), pipelines.rayTracing.pipeline->getHandle(), 0, groupCount, to_u32(sbtSize), shaderHandleStorage.data()));

	// Allocate a buffer for storing the SBT
	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = sbtSize;
	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;
	std::unique_ptr<Buffer> stagingBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo, device->getPhysicalDevice().getRayTracingPipelineProperties().shaderGroupBaseAlignment);
	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR;
	memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

	m_rtSBTBuffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo, device->getPhysicalDevice().getRayTracingPipelineProperties().shaderGroupBaseAlignment);
	setDebugUtilsObjectName(device->getHandle(), m_rtSBTBuffer->getHandle(), "SBT Buffer");

	void *mappedData = stagingBuffer->map();
	uint8_t *pData = reinterpret_cast<uint8_t *>(mappedData);
	for (uint32_t g = 0; g < groupCount; g++)
	{
		memcpy(pData, shaderHandleStorage.data() + g * groupHandleSize, groupHandleSize);
		pData += groupSizeAligned;
	}
	stagingBuffer->unmap();
	stagingBuffer->flush();

	copyBufferToBuffer(*stagingBuffer, *m_rtSBTBuffer, sbtSize);
}

void MainApp::raytrace()
{
	debugUtilBeginLabel(frameData.commandBuffers[currentFrame][0]->getHandle(), "Raytrace");

	std::array<VkDescriptorSet, 6> descSets{
		raytracingDescriptorSet->getHandle(),
		globalDescriptorSet->getHandle(),
		objectDescriptorSet->getHandle(),
		textureDescriptorSet->getHandle(),
		allGltfMaterialSamplersDescriptorSet->getHandle(),
		gltfMaterialDescriptorSet->getHandle()
	};
	vkCmdBindPipeline(frameData.commandBuffers[currentFrame][0]->getHandle(), VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipelines.rayTracing.pipeline->getHandle());
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipelines.rayTracing.pipelineState->getPipelineLayout().getHandle(), 0,
		to_u32(descSets.size()), descSets.data(), 0, nullptr);
	vkCmdPushConstants(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelines.rayTracing.pipelineState->getPipelineLayout().getHandle(),
		VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR,
		0, sizeof(RaytracingPushConstants), &raytracingPushConstants);


	// Size of a program identifier
	uint32_t groupSize = align_up(device->getPhysicalDevice().getRayTracingPipelineProperties().shaderGroupHandleSize, device->getPhysicalDevice().getRayTracingPipelineProperties().shaderGroupBaseAlignment);
	uint32_t groupStride = groupSize;

	VkBufferDeviceAddressInfo bufferDeviceAddressInfo = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO_KHR };
	bufferDeviceAddressInfo.buffer = m_rtSBTBuffer->getHandle();
	VkDeviceAddress sbtAddress = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);

	std::array<VkStridedDeviceAddressRegionKHR, 4> strideAddresses{
		VkStridedDeviceAddressRegionKHR{sbtAddress + 0u * groupSize, groupStride, groupSize * 1},  // raygen
		VkStridedDeviceAddressRegionKHR{sbtAddress + 1u * groupSize, groupStride, groupSize * 2},  // miss
		VkStridedDeviceAddressRegionKHR{sbtAddress + 3u * groupSize, groupStride, groupSize * 1},  // hit
		VkStridedDeviceAddressRegionKHR{0u, 0u, 0u}                                                // callable
	};

	vkCmdTraceRaysKHR(frameData.commandBuffers[currentFrame][0]->getHandle(), &strideAddresses[0], &strideAddresses[1], &strideAddresses[2], &strideAddresses[3],
		swapchain->getProperties().imageExtent.width, swapchain->getProperties().imageExtent.height, 1);

	debugUtilEndLabel(frameData.commandBuffers[currentFrame][0]->getHandle());
}

} // namespace vulkr

int main()
{
	vulkr::Platform platform;
	std::unique_ptr<vulkr::MainApp> app = std::make_unique<vulkr::MainApp>(platform, "Vulkr Main");

	platform.initialize(std::move(app));
	platform.prepareApplication();

	platform.runMainProcessingLoop();
	platform.terminate();

	return EXIT_SUCCESS;
}

