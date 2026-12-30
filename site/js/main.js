(() => {
  // ---------------------------------------------------------------------------
  // Model Profiles (mirrors PROFILES in sd-proxy.py)
  // ---------------------------------------------------------------------------
  const MODELS = [
    {
      id: "sd-cpp-local",
      name: "FLUX.2 Klein 4B",
      license: "Apache-2.0",
      apache: true,
      supportsEdit: true,
      desc: "Default fast profile for everyday generation and reference-conditioned edits.",
      steps: "4 steps (CFG 1.0)",
      speed: "~16s warm / ~32s cold (512²)",
      quant: "Q8_0 (4.0 GiB)",
      encoder: "Qwen3-4B-Q4_K_M",
      vae: "ae.safetensors (FLUX.2)",
      repo: "leejet/FLUX.2-klein-4B-GGUF"
    },
    {
      id: "sd-zimage",
      name: "Z-Image Turbo 6B",
      license: "Apache-2.0",
      apache: true,
      supportsEdit: false,
      desc: "Stronger typography rendering and photorealism for text-to-image and img2img.",
      steps: "8 steps (CFG 1.0)",
      speed: "~55s cold (512²)",
      quant: "Q8_0 (6.1 GiB)",
      encoder: "Qwen3-4B-Instruct-2507",
      vae: "ae_flux.safetensors (FLUX.1)",
      repo: "leejet/Z-Image-Turbo-GGUF"
    },
    {
      id: "sd-flux3",
      name: "FLUX.3 Image Klein 5.6B",
      license: "FLUX Kommunity",
      apache: false,
      supportsEdit: true,
      desc: "Highest quality profile with Euler sampling and reference-edit support (check non-commercial terms).",
      steps: "16 steps (CFG 1.0, euler)",
      speed: "~65s cold (512²)",
      quant: "Q8_0 (5.7 GiB)",
      encoder: "Qwen3VL-4B-Instruct-Q4_K_M",
      vae: "ae.safetensors (FLUX.2)",
      repo: "leejet/flux-3-image-klein-GGUF"
    }
  ];

  // ---------------------------------------------------------------------------
  // MCP Tools (mirrors TOOLS in mcp_server.py)
  // ---------------------------------------------------------------------------
  const MCP_TOOLS = [
    { name: "visus_status", desc: "Inspect proxy health, active sd-server profile, RSS memory, and available models." },
    { name: "visus_unload", desc: "Stop sd-server immediately to free model RAM/VRAM while keeping the proxy alive." },
    { name: "visus_generate_image", desc: "Text-to-image generation with size, steps, cfg_scale, seed, sampler, and history saving." },
    { name: "visus_img2img", desc: "Transform an input image guided by a prompt and denoising_strength (all 3 models)." },
    { name: "visus_edit_image", desc: "Reference-conditioned image editing on FLUX.2 Klein 4B and FLUX.3 Image Klein." },
    { name: "visus_postprocess_image", desc: "Apple Vision background removal, 2×/4× Lanczos upscale, resize, format conversion, metadata strip." },
    { name: "visus_list_history", desc: "Browse persisted runs and metadata stored in generated/." },
    { name: "visus_delete_history", desc: "Remove a specific run and its generated image files." },
    { name: "visus_prune_history", desc: "Prune older runs by count, age in days, or total disk size." },
    { name: "visus_export_pack", desc: "Generate multi-size/format asset variants as JSON or a visus-pack.zip bundle." }
  ];

  // ---------------------------------------------------------------------------
  // API Code Snippets
  // ---------------------------------------------------------------------------
  const SNIPPETS = {
    openai: `from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:3921/v1",
    api_key="local",  # keyless proxy
)

resp = client.images.generate(
    model="sd-cpp-local",  # or "sd-zimage", "sd-flux3"
    prompt="A ceramic espresso cup on warm slate, studio morning light",
    size="512x512",
)
print(resp.data[0].b64_json[:64], "...")`,

    curl: `curl -s http://127.0.0.1:3921/v1/images/generations \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "sd-zimage",
    "prompt": "Minimalist architectural courtyard at dusk, editorial photography",
    "size": "512x512"
  }' | jq -r '.data[0].b64_json' | base64 -d > out.png`,

    bifrost: `# Bifrost custom provider config (OpenAI type, keyless)
# Base URL: http://192.168.1.50:3921
#
# Use these model strings directly from n8n or any Bifrost client:
#   visus/sd-cpp-local   -> FLUX.2 Klein 4B  (4 steps, Apache-2.0)
#   visus/sd-zimage      -> Z-Image Turbo 6B (8 steps, Apache-2.0)
#   visus/sd-flux3       -> FLUX.3 Klein 5.6B (16 steps, FLUX Kommunity)

curl -s http://127.0.0.1:3921/api/status | jq .`,

    postprocess: `# Remove background (macOS Apple Vision), upscale 2x, export WebP
curl -s "http://127.0.0.1:3921/api/postprocess?raw=1" \\
  -H "Content-Type: application/json" \\
  -d '{
    "image_url": "/api/history/img/20261225-140203-be6fa5__0_sd-flux3.png",
    "remove_bg": true,
    "upscale": 2,
    "format": "webp"
  }' > fox-clean.webp`,

    mcp: `{
  "mcpServers": {
    "visus-stdio": {
      "command": "/usr/bin/python3",
      "args": ["/path/to/visus/mcp_server.py"],
      "env": { "VISUS_URL": "http://127.0.0.1:3921" }
    }
  }
}

# Or connect directly over HTTP JSON-RPC:
# POST http://127.0.0.1:3921/mcp`
  };

  // ---------------------------------------------------------------------------
  // Render Models Grid + Filter
  // ---------------------------------------------------------------------------
  const modelsGrid = document.getElementById("models-grid");

  function renderModels(filter = "all") {
    if (!modelsGrid) return;
    const list = MODELS.filter((m) => {
      if (filter === "edit") return m.supportsEdit;
      if (filter === "apache") return m.apache;
      return true;
    });

    modelsGrid.innerHTML = list
      .map(
        (m) => `
      <article class="model-card">
        <div class="model-top">
          <span class="model-id mono">${m.id}</span>
          <span class="model-license mono ${m.apache ? "" : "restricted"}">${m.license}</span>
        </div>
        <h3>${m.name}</h3>
        <p class="model-desc">${m.desc}</p>
        <ul class="model-specs mono">
          <li><span>Sampling</span><strong>${m.steps}</strong></li>
          <li><span>Measured</span><strong>${m.speed}</strong></li>
          <li><span>Weights</span><strong>${m.quant}</strong></li>
          <li><span>Ref Edit</span><strong>${m.supportsEdit ? "Supported" : "img2img only"}</strong></li>
          <li><span>Text Enc</span><strong>${m.encoder}</strong></li>
          <li><span>VAE</span><strong>${m.vae}</strong></li>
          <li><span>Source</span><strong><a class="inline-link" href="https://huggingface.co/${m.repo}" target="_blank" rel="noopener">${m.repo} ↗</a></strong></li>
        </ul>
      </article>`
      )
      .join("");
  }

  renderModels("all");

  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderModels(btn.dataset.filter);
    });
  });

  // ---------------------------------------------------------------------------
  // Render MCP Tools Grid
  // ---------------------------------------------------------------------------
  const mcpGrid = document.getElementById("mcp-grid");
  if (mcpGrid) {
    mcpGrid.innerHTML = MCP_TOOLS.map(
      (tool) => `
      <div class="mcp-item">
        <span class="mcp-name mono">${tool.name}</span>
        <span class="mcp-desc">${tool.desc}</span>
      </div>`
    ).join("");
  }

  // ---------------------------------------------------------------------------
  // API Console Tabs & Copy Buttons
  // ---------------------------------------------------------------------------
  const consoleCodeEl = document.getElementById("console-code");
  function setSnippet(key) {
    if (consoleCodeEl && SNIPPETS[key]) {
      consoleCodeEl.textContent = SNIPPETS[key];
    }
  }
  setSnippet("openai");

  document.querySelectorAll(".console-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".console-tab").forEach((t) => {
        t.classList.remove("active");
        t.setAttribute("aria-selected", "false");
      });
      tab.classList.add("active");
      tab.setAttribute("aria-selected", "true");
      setSnippet(tab.dataset.tab);
    });
  });

  function copyWithFeedback(text, btn) {
    if (!navigator.clipboard) return;
    navigator.clipboard.writeText(text).then(() => {
      const orig = btn.textContent;
      btn.textContent = "Copied";
      setTimeout(() => (btn.textContent = orig), 1400);
    });
  }

  const copyConsoleBtn = document.getElementById("copy-code-btn");
  if (copyConsoleBtn && consoleCodeEl) {
    copyConsoleBtn.addEventListener("click", () => copyWithFeedback(consoleCodeEl.textContent, copyConsoleBtn));
  }

  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.dataset.copyTarget);
      if (target) copyWithFeedback(target.textContent, btn);
    });
  });

  // ---------------------------------------------------------------------------
  // Sample Gallery (4 WebP samples generated locally with Visus sd-flux3) & Lightbox
  // ---------------------------------------------------------------------------
  const SAMPLES = [
    {
      src: "assets/sample-bookshop.webp",
      alt: "Minimalist Japanese bookshop storefront at twilight with a glowing cyan neon VISUS sign, generated locally with Visus sd-flux3",
      tag: "sd-flux3",
      meta: "52.9s · 512×512",
      title: "Twilight bookshop storefront",
      spec: "FLUX.3 Image Klein · 16 steps · CFG 1.0 · euler · seed 4202"
    },
    {
      src: "assets/sample-prism.webp",
      alt: "Clear optical glass triangular prism refracting cyan, indigo, and magenta caustics on dark paper, generated locally with Visus sd-flux3",
      tag: "sd-flux3",
      meta: "74.2s · 512×512",
      title: "Optical prism & caustics",
      spec: "FLUX.3 Image Klein · 16 steps · CFG 1.0 · euler · seed 4201"
    },
    {
      src: "assets/sample-espresso.webp",
      alt: "Matte charcoal ceramic espresso cup and saucer on dark slate with subtle steam, generated locally with Visus sd-flux3",
      tag: "sd-flux3",
      meta: "71.0s · 512×512",
      title: "Espresso cup on slate",
      spec: "FLUX.3 Image Klein · 16 steps · CFG 1.0 · euler · seed 4203"
    },
    {
      src: "assets/sample-alpine.webp",
      alt: "Misty alpine lake at sunrise with snow-dusted peaks reflecting in still water, generated locally with Visus sd-flux3",
      tag: "sd-flux3",
      meta: "56.4s · 512×512",
      title: "Misty alpine mirror",
      spec: "FLUX.3 Image Klein · 16 steps · CFG 1.0 · euler · seed 4204"
    }
  ];

  let activeSample = 0;
  const sampleMainImg = document.getElementById("sample-main-img");
  const sampleTag = document.getElementById("sample-tag");
  const sampleCounter = document.getElementById("sample-counter");
  const sampleTitle = document.getElementById("sample-title");
  const sampleSpec = document.getElementById("sample-spec");
  const sampleThumbs = document.getElementById("sample-thumbs");
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxCaption = document.getElementById("lightbox-caption");
  const openLightbox = document.getElementById("open-lightbox");
  const closeLightbox = document.getElementById("close-lightbox");

  if (sampleThumbs) {
    sampleThumbs.innerHTML = SAMPLES.map(
      (s, i) => `
      <button type="button" class="sample-thumb ${i === 0 ? "active" : ""}" data-sample-idx="${i}" role="tab" aria-selected="${i === 0 ? "true" : "false"}" aria-label="View example ${i + 1}: ${s.title}">
        <img src="${s.src}" alt="" width="100" height="100" loading="lazy" />
      </button>`
    ).join("");

    sampleThumbs.querySelectorAll(".sample-thumb").forEach((btn) => {
      btn.addEventListener("click", () => showSample(Number(btn.dataset.sampleIdx)));
    });
  }

  function showSample(index) {
    activeSample = (index + SAMPLES.length) % SAMPLES.length;
    const s = SAMPLES[activeSample];
    if (sampleMainImg) {
      sampleMainImg.src = s.src;
      sampleMainImg.alt = s.alt;
    }
    if (sampleTag) sampleTag.textContent = s.tag;
    if (sampleCounter) sampleCounter.textContent = `${activeSample + 1} / ${SAMPLES.length} · ${s.meta}`;
    if (sampleTitle) sampleTitle.textContent = s.title;
    if (sampleSpec) sampleSpec.textContent = s.spec;
    if (lightboxImg) {
      lightboxImg.src = s.src;
      lightboxImg.alt = s.alt;
    }
    if (lightboxCaption) lightboxCaption.textContent = `${s.tag} · ${s.title} · ${s.spec}`;

    document.querySelectorAll(".sample-thumb").forEach((th, i) => {
      th.classList.toggle("active", i === activeSample);
      th.setAttribute("aria-selected", i === activeSample ? "true" : "false");
    });
  }

  showSample(0);

  const samplePrev = document.getElementById("sample-prev");
  const sampleNext = document.getElementById("sample-next");
  const lbPrev = document.getElementById("lightbox-prev");
  const lbNext = document.getElementById("lightbox-next");
  if (samplePrev) samplePrev.addEventListener("click", () => showSample(activeSample - 1));
  if (sampleNext) sampleNext.addEventListener("click", () => showSample(activeSample + 1));
  if (lbPrev) lbPrev.addEventListener("click", () => showSample(activeSample - 1));
  if (lbNext) lbNext.addEventListener("click", () => showSample(activeSample + 1));

  function setLightbox(open) {
    if (!lightbox) return;
    lightbox.hidden = !open;
    document.body.style.overflow = open ? "hidden" : "";
  }

  if (openLightbox) openLightbox.addEventListener("click", () => setLightbox(true));
  if (closeLightbox) closeLightbox.addEventListener("click", () => setLightbox(false));
  if (lightbox) {
    lightbox.addEventListener("click", (e) => {
      if (e.target === lightbox) setLightbox(false);
    });
  }
  document.addEventListener("keydown", (e) => {
    if (!lightbox || lightbox.hidden) return;
    if (e.key === "Escape") setLightbox(false);
    if (e.key === "ArrowLeft") showSample(activeSample - 1);
    if (e.key === "ArrowRight") showSample(activeSample + 1);
  });

  // ---------------------------------------------------------------------------
  // Theme Toggle (synced with Visus Studio: dark / paper)
  // ---------------------------------------------------------------------------
  const rootEl = document.documentElement;
  const themeToggle = document.getElementById("theme-toggle");
  const savedTheme = (() => {
    try { return localStorage.getItem("visus-theme"); } catch { return null; }
  })();
  if (savedTheme === "paper" || savedTheme === "dark") {
    rootEl.setAttribute("data-theme", savedTheme);
  }

  function syncThemeLabel() {
    if (!themeToggle) return;
    const isDark = rootEl.getAttribute("data-theme") !== "paper";
    const label = isDark ? "Switch to light theme" : "Switch to dark theme";
    themeToggle.setAttribute("aria-label", label);
    themeToggle.setAttribute("title", label);
  }
  syncThemeLabel();

  // Accessible mobile navigation menu
  const menuToggle = document.getElementById("mobile-menu-toggle");
  const primaryNav = document.getElementById("primary-nav");
  if (menuToggle && primaryNav) {
    function setMenuOpen(open) {
      primaryNav.classList.toggle("is-open", open);
      menuToggle.setAttribute("aria-expanded", open ? "true" : "false");
      menuToggle.setAttribute("aria-label", open ? "Close navigation menu" : "Open navigation menu");
    }
    menuToggle.addEventListener("click", () => {
      setMenuOpen(!primaryNav.classList.contains("is-open"));
    });
    primaryNav.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => setMenuOpen(false));
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && primaryNav.classList.contains("is-open")) {
        setMenuOpen(false);
        menuToggle.focus();
      }
    });
  }

  if (themeToggle) {
    themeToggle.addEventListener("click", () => {
      const next = rootEl.getAttribute("data-theme") === "paper" ? "dark" : "paper";
      rootEl.setAttribute("data-theme", next);
      try { localStorage.setItem("visus-theme", next); } catch {}
      syncThemeLabel();
    });
  }

  // ---------------------------------------------------------------------------
  // Hero Optical Reticle Canvas (reads live Studio theme tokens)
  // ---------------------------------------------------------------------------
  const canvas = document.getElementById("hero-optics");
  if (canvas && canvas.getContext) {
    const ctx = canvas.getContext("2d");
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let t = 0;

    function draw() {
      const styles = getComputedStyle(rootEl);
      const accent = styles.getPropertyValue("--cyan").trim() || "#58a6ff";
      const okColor = styles.getPropertyValue("--ok").trim() || "#3fb950";
      const gridColor = rootEl.getAttribute("data-theme") === "paper"
        ? "rgba(244, 240, 232, 0.08)"
        : "rgba(48, 54, 61, 0.45)";
      const isPaper = rootEl.getAttribute("data-theme") === "paper";
      const secondary = isPaper ? "#d29922" : okColor;

      const w = canvas.width;
      const h = canvas.height;
      const cx = w / 2;
      const cy = h / 2;
      ctx.clearRect(0, 0, w, h);

      // Subtle coordinate grid
      ctx.strokeStyle = gridColor;
      ctx.lineWidth = 1;
      for (let x = 26; x < w; x += 26) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
      }
      for (let y = 22; y < h; y += 22) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
      }

      // Concentric focus rings
      const grad = ctx.createLinearGradient(cx - 100, cy - 80, cx + 100, cy + 80);
      grad.addColorStop(0, accent);
      grad.addColorStop(1, secondary);

      const pulse = Math.sin(t * 1.4) * 4;
      [78 + pulse, 54 - pulse * 0.5, 28].forEach((r, i) => {
        ctx.strokeStyle = i === 0 ? grad : i === 1 ? accent : secondary;
        ctx.globalAlpha = i === 0 ? 0.9 : i === 1 ? 0.4 : 0.6;
        ctx.lineWidth = i === 0 ? 1.6 : 1.1;
        ctx.beginPath();
        ctx.arc(cx, cy, r, t * (i % 2 === 0 ? 0.35 : -0.5), t * (i % 2 === 0 ? 0.35 : -0.5) + Math.PI * (i === 2 ? 2 : 1.65));
        ctx.stroke();
      });
      ctx.globalAlpha = 1;

      // Latent V-prism vector lines
      const span = 52 + pulse * 0.7;
      ctx.strokeStyle = grad;
      ctx.lineWidth = 1.6;
      [-10, 0, 10].forEach((offset) => {
        ctx.beginPath();
        ctx.moveTo(cx - span + offset * 0.6, cy - 38);
        ctx.lineTo(cx, cy + 44 + offset * 0.4);
        ctx.lineTo(cx + span - offset * 0.6, cy - 38);
        ctx.stroke();
      });

      // Corner reticle ticks
      ctx.strokeStyle = "rgba(139, 148, 158, 0.5)";
      ctx.lineWidth = 1.2;
      const bw = 112;
      const bh = 68;
      const len = 14;
      [
        [cx - bw, cy - bh, 1, 1],
        [cx + bw, cy - bh, -1, 1],
        [cx - bw, cy + bh, 1, -1],
        [cx + bw, cy + bh, -1, -1]
      ].forEach(([x, y, dx, dy]) => {
        ctx.beginPath();
        ctx.moveTo(x + dx * len, y);
        ctx.lineTo(x, y);
        ctx.lineTo(x, y + dy * len);
        ctx.stroke();
      });

      if (!reducedMotion) {
        t += 0.018;
        requestAnimationFrame(draw);
      }
    }

    draw();
  }
})();
