async function runEngine() {
    if (!navigator.gpu) {
        alert("WebGPU is not enabled or supported on this system/browser.");
        return;
    }

    const adapter = await navigator.gpu.requestAdapter({
        powerPreference: "high-performance"
    });

    if (!adapter) {
        console.error("No appropriate GPU adapter found.");
        return;
    }

    if (adapter.info) {
        console.log(
            `%c Engine running on: ${adapter.info.vendor} - ${adapter.info.architecture}`,
            "color: #00ffcc; font-weight: bold;"
        );
    }

    const device = await adapter.requestDevice();

    const canvas = document.getElementById("canvas");
    const context = canvas.getContext("webgpu");
    const canvasFormat = navigator.gpu.getPreferredCanvasFormat();

    let width = window.innerWidth;
    let height = window.innerHeight;

    function resizeCanvas() {
        width = window.innerWidth;
        height = window.innerHeight;
        canvas.width = width;
        canvas.height = height;
        context.configure({
            device,
            format: canvasFormat,
            alphaMode: "opaque"
        });
    }

    resizeCanvas();

    const computeSrc = await fetch("compute.wgsl").then(r => r.text());
    const renderSrc = await fetch("render.wgsl").then(r => r.text());

    const computeModule = device.createShaderModule({ code: computeSrc });
    const renderModule = device.createShaderModule({ code: renderSrc });

    const computePipeline = device.createComputePipeline({
        layout: "auto",
        compute: { module: computeModule, entryPoint: "cs_main" }
    });

    const renderPipeline = device.createRenderPipeline({
        layout: "auto",
        vertex: { module: renderModule, entryPoint: "vs_main" },
        fragment: {
            module: renderModule,
            entryPoint: "fs_main",
            targets: [{ format: canvasFormat }]
        },
        primitive: { topology: "triangle-list" }
    });

    const uniformBufferSize = 32;
    const uniformBuffer = device.createBuffer({
        size: uniformBufferSize,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });

    const uniformDataBuffer = new ArrayBuffer(uniformBufferSize);
    const floatView = new Float32Array(uniformDataBuffer);
    const uintView = new Uint32Array(uniformDataBuffer);

    function createStorageTexture() {
        return device.createTexture({
            size: [width, height],
            format: "rgba32float",
            usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING
        });
    }

    let texA = createStorageTexture();
    let texB = createStorageTexture();

    function buildBindGroups(readTex, writeTex) {
        const computeBG = device.createBindGroup({
            layout: computePipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: uniformBuffer } },
                { binding: 1, resource: writeTex.createView() },
                { binding: 2, resource: readTex.createView() }
            ]
        });

        const renderBG = device.createBindGroup({
            layout: renderPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: writeTex.createView() }
            ]
        });

        return { compute: computeBG, render: renderBG };
    }

    let bindGroupsA = buildBindGroups(texB, texA);
    let bindGroupsB = buildBindGroups(texA, texB);

    let sampleIdx = 0;
    let forceReset = 1;
    let currentSpin = 0.90;

    let theta = Math.PI / 2;
    let phi = 0;
    let radius = 15.0;
    let isDragging = false;
    let previousMouseX = 0;
    let previousMouseY = 0;

    canvas.addEventListener("mousedown", (e) => {
        isDragging = true;
        previousMouseX = e.clientX;
        previousMouseY = e.clientY;
    });

    window.addEventListener("mousemove", (e) => {
        if (!isDragging) return;
        const deltaX = e.clientX - previousMouseX;
        const deltaY = e.clientY - previousMouseY;

        phi -= deltaX * 0.005;
        theta = Math.max(0.01, Math.min(Math.PI - 0.01, theta - deltaY * 0.005));

        previousMouseX = e.clientX;
        previousMouseY = e.clientY;
        forceReset = 1;
    });

    window.addEventListener("mouseup", () => {
        isDragging = false;
    });

    const spinSlider = document.getElementById("spin");
    const spinValueDisplay = document.getElementById("spin-val");
    const sampleDisplay = document.getElementById("sample-count");
    const resetBtn = document.getElementById("reset-btn");

    if (spinSlider) {
        spinSlider.addEventListener("input", (e) => {
            currentSpin = parseFloat(e.target.value);
            if (spinValueDisplay) spinValueDisplay.innerText = currentSpin.toFixed(3);
            forceReset = 1;
        });
        if (spinValueDisplay) spinValueDisplay.innerText = currentSpin.toFixed(3);
    }

    if (resetBtn) {
        resetBtn.addEventListener("click", () => {
            forceReset = 1;
        });
    }

    window.addEventListener("resize", () => {
        resizeCanvas();

        texA.destroy();
        texB.destroy();
        texA = createStorageTexture();
        texB = createStorageTexture();

        bindGroupsA = buildBindGroups(texB, texA);
        bindGroupsB = buildBindGroups(texA, texB);

        forceReset = 1;
        sampleIdx = 0;
    });

    function loop() {
        if (forceReset === 1) {
            sampleIdx = 0;
        }

        if (sampleDisplay) sampleDisplay.innerText = String(sampleIdx);

        const camX = radius * Math.sin(theta) * Math.cos(phi);
        const camY = radius * Math.sin(theta) * Math.sin(phi);
        const camZ = radius * Math.cos(theta);

        floatView[0] = camX;
        floatView[1] = camY;
        floatView[2] = camZ;
        floatView[3] = currentSpin;
        floatView[4] = width;
        floatView[5] = height;
        uintView[6] = sampleIdx;
        uintView[7] = forceReset;

        device.queue.writeBuffer(uniformBuffer, 0, uniformDataBuffer);

        const activeGroups = (sampleIdx % 2 === 0) ? bindGroupsA : bindGroupsB;

        const commandEncoder = device.createCommandEncoder();

        {
            const computePass = commandEncoder.beginComputePass();
            computePass.setPipeline(computePipeline);
            computePass.setBindGroup(0, activeGroups.compute);
            computePass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16));
            computePass.end();
        }

        {
            const renderPass = commandEncoder.beginRenderPass({
                colorAttachments: [{
                    view: context.getCurrentTexture().createView(),
                    clearValue: { r: 0, g: 0, b: 0, a: 1 },
                    loadOp: "clear",
                    storeOp: "store"
                }]
            });

            renderPass.setPipeline(renderPipeline);
            renderPass.setBindGroup(0, activeGroups.render);
            renderPass.draw(3);
            renderPass.end();
        }

        device.queue.submit([commandEncoder.finish()]);

        forceReset = 0;
        sampleIdx += 1;
        requestAnimationFrame(loop);
    }

    requestAnimationFrame(loop);
}

runEngine();