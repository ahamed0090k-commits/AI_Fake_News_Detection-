/**
 * Multimodal AI-Based Fake News Detection System - Client Interactions
 * Handles mobile nav, character counters, drag-and-drop image previews,
 * client-side format/size validation, progress indicator, and delete prompts.
 */

document.addEventListener("DOMContentLoaded", () => {
  if (window.lucide && typeof window.lucide.createIcons === "function") {
    window.lucide.createIcons();
  }

  // Mobile navigation toggle
  const navToggle = document.getElementById("navToggle");
  const navMenu = document.getElementById("navMenu");
  if (navToggle && navMenu) {
    navToggle.addEventListener("click", () => {
      const isOpen = navMenu.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", String(isOpen));
    });
  }

  // Dismiss flash messages
  document.querySelectorAll("[data-dismiss-alert]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const alertBox = btn.closest(".alert");
      if (alertBox) alertBox.remove();
    });
  });

  // Text input & character counter helpers
  const headlineInput = document.getElementById("headline");
  const newsTextarea = document.getElementById("news_text");
  const charCounter = document.getElementById("charCounter");
  const clearBtn = document.getElementById("clearNewsBtn");
  const clientValidationMsg = document.getElementById("clientValidationMsg");

  const minLen = Number(newsTextarea?.dataset.minLength || 20);
  const maxLen = Number(newsTextarea?.dataset.maxLength || 15000);

  function combinedTextLength() {
    const h = (headlineInput?.value || "").trim();
    const b = (newsTextarea?.value || "").trim();
    if (h && b) return h.length + 2 + b.length;
    return (h || b).length;
  }

  function showClientError(message) {
    if (!clientValidationMsg) return;
    clientValidationMsg.innerHTML = `<div class="alert-content"><span>${message}</span></div>`;
    clientValidationMsg.style.display = "flex";
  }

  function clearClientError() {
    if (!clientValidationMsg) return;
    clientValidationMsg.style.display = "none";
    clientValidationMsg.textContent = "";
  }

  function updateCounter() {
    if (!newsTextarea || !charCounter) return;
    const len = combinedTextLength();
    charCounter.textContent = `${len} / ${maxLen} characters`;
    charCounter.classList.remove("valid", "invalid");
    if (len === 0) return;
    charCounter.classList.add(len >= minLen && len <= maxLen ? "valid" : "invalid");
  }

  if (newsTextarea) {
    updateCounter();
    newsTextarea.addEventListener("input", () => {
      updateCounter();
      clearClientError();
    });
  }
  if (headlineInput) {
    headlineInput.addEventListener("input", () => {
      updateCounter();
      clearClientError();
    });
  }

  if (clearBtn) {
    clearBtn.addEventListener("click", () => {
      if (headlineInput) headlineInput.value = "";
      if (newsTextarea) newsTextarea.value = "";
      updateCounter();
      clearClientError();
      (headlineInput || newsTextarea)?.focus();
    });
  }

  // Sample news buttons
  document.querySelectorAll("[data-sample-text]").forEach((button) => {
    button.addEventListener("click", () => {
      if (!newsTextarea) return;
      if (headlineInput) {
        headlineInput.value = button.getAttribute("data-sample-headline") || "";
      }
      newsTextarea.value = button.getAttribute("data-sample-text") || "";
      updateCounter();
      clearClientError();
      newsTextarea.focus();
    });
  });

  // Drag-and-drop Image Upload & Preview
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("image_file");
  const browseBtn = document.getElementById("browseImageBtn");
  const previewBox = document.getElementById("imagePreviewBox");
  const previewImg = document.getElementById("imagePreviewImg");
  const previewName = document.getElementById("imagePreviewName");
  const previewSize = document.getElementById("imagePreviewSize");
  const removeImageBtn = document.getElementById("removeImageBtn");

  const allowedTypes = ["image/jpeg", "image/png", "image/webp"];
  const maxBytes = Number(fileInput?.dataset.maxMb || 5) * 1024 * 1024;

  function resetImagePreview() {
    if (fileInput) fileInput.value = "";
    if (previewImg) previewImg.src = "";
    if (previewBox) previewBox.classList.remove("active");
    if (previewName) previewName.textContent = "";
    if (previewSize) previewSize.textContent = "";
  }

  function handleSelectedFile(file) {
    clearClientError();
    if (!file) {
      resetImagePreview();
      return;
    }

    const ext = file.name.split(".").pop()?.toLowerCase() || "";
    const validExt = ["jpg", "jpeg", "png", "webp"].includes(ext);
    if (!validExt || (file.type && !allowedTypes.includes(file.type))) {
      resetImagePreview();
      showClientError("Unsupported image format. Please choose a JPG, JPEG, PNG, or WEBP file.");
      return;
    }

    if (file.size > maxBytes) {
      resetImagePreview();
      showClientError(`Image file is too large. Maximum allowed size is ${Math.round(maxBytes / (1024 * 1024))} MB.`);
      return;
    }

    if (previewName) previewName.textContent = file.name;
    if (previewSize) previewSize.textContent = `${(file.size / 1024).toFixed(1)} KB`;

    const reader = new FileReader();
    reader.onload = (e) => {
      if (previewImg && e.target?.result) {
        previewImg.src = String(e.target.result);
      }
      if (previewBox) previewBox.classList.add("active");
    };
    reader.readAsDataURL(file);
  }

  if (browseBtn && fileInput) {
    browseBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      fileInput.click();
    });
  }

  if (dropZone && fileInput) {
    dropZone.addEventListener("click", () => fileInput.click());

    ["dragenter", "dragover"].forEach((evt) => {
      dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach((evt) => {
      dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.classList.remove("dragover");
      });
    });

    dropZone.addEventListener("drop", (e) => {
      const files = e.dataTransfer?.files;
      if (files && files.length > 0) {
        const dt = new DataTransfer();
        dt.items.add(files[0]);
        fileInput.files = dt.files;
        handleSelectedFile(files[0]);
      }
    });

    fileInput.addEventListener("change", () => {
      handleSelectedFile(fileInput.files?.[0]);
    });
  }

  if (removeImageBtn) {
    removeImageBtn.addEventListener("click", () => {
      resetImagePreview();
      clearClientError();
    });
  }

  // Form submission validation + progress indicator
  const analysisForm = document.querySelector("[data-analysis-form]");
  const submitBtn = document.getElementById("analyseBtn");
  const loadingIndicator = document.getElementById("loadingIndicator");

  if (analysisForm) {
    const mode = analysisForm.getAttribute("data-analysis-form");
    analysisForm.addEventListener("submit", (event) => {
      clearClientError();

      if (mode === "text" || mode === "combined") {
        const len = combinedTextLength();
        if (len < minLen || len > maxLen) {
          event.preventDefault();
          showClientError(
            len < minLen
              ? `Please enter at least ${minLen} characters (currently ${len}).`
              : `Text exceeds the maximum limit of ${maxLen} characters.`
          );
          return;
        }
      }

      if (mode === "image" || mode === "combined") {
        if (!fileInput || !fileInput.files || fileInput.files.length === 0) {
          event.preventDefault();
          showClientError("Please select or drop an image (JPG, JPEG, PNG, or WEBP) to analyse.");
          return;
        }
      }

      if (submitBtn) submitBtn.disabled = true;
      if (loadingIndicator) loadingIndicator.classList.add("active");
    });
  }

  // Delete confirmation
  document.querySelectorAll("[data-confirm-delete]").forEach((form) => {
    form.addEventListener("submit", (event) => {
      const ok = window.confirm("Are you sure you want to delete this analysis record?");
      if (!ok) event.preventDefault();
    });
  });
});
