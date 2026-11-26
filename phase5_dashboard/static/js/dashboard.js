const API_BASE = "http://localhost:5000";

const STATUS_COLORS = {
  "Active": "#ef4444",
  "In Repair": "#f59e0b",
  "Resolved": "#22c55e"
};

// Initialize Leaflet map
const map = L.map("map").setView([12.9716, 77.5946], 15);
L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  attribution: "&copy; OpenStreetMap contributors"
}).addTo(map);

const markerLayer = L.layerGroup().addTo(map);
const markersById = {};
let hasCenteredOnce = false;

const statusFilterEl = document.getElementById("status-filter");
const ticketListEl = document.getElementById("ticket-list");
const refreshBtn = document.getElementById("refresh-btn");

// Upload & Detection Window elements
const uploadInput = document.getElementById("media-upload");
const uploadBtn = document.getElementById("upload-btn");
const detectionModal = document.getElementById("detection-modal");
const closeModalBtn = document.getElementById("close-modal-btn");
const detectionStatus = document.getElementById("detection-status");
const detectionViewer = document.getElementById("detection-viewer");

function buildPopupHtml(outage) {
  const filename = outage.snapshot
    ? outage.snapshot.split(/[/\\]/).pop()
    : null;
  const imgTag = filename
    ? `<img src="${API_BASE}/snapshots/${filename}" alt="Outage frame snapshot" />`
    : "";

  return `
    <div class="popup-content">
      <strong>Outage #${outage.id}</strong> (${outage.severity} Severity)<br />
      <b>Status:</b> ${outage.status}<br />
      <b>Confidence:</b> ${(outage.confidence * 100).toFixed(1)}%<br />
      <b>Verifications:</b> ${outage.verification_count} frame(s)<br />
      <b>GPS:</b> ${outage.latitude.toFixed(6)}, ${outage.longitude.toFixed(6)}
      ${imgTag}
      <div class="popup-actions">
        ${outage.status !== "In Repair" ? `<button class="btn-repair" onclick="updateStatus(${outage.id}, 'In Repair')">In Repair</button>` : ""}
        ${outage.status !== "Resolved" ? `<button class="btn-resolve" onclick="updateStatus(${outage.id}, 'Resolved')">Resolve</button>` : ""}
        ${outage.status === "Resolved" ? `<button class="btn-reopen" onclick="updateStatus(${outage.id}, 'Active')">Reopen</button>` : ""}
      </div>
    </div>
  `;
}

function updateStats(allOutages) {
  document.getElementById("count-total").textContent = allOutages.length;
  document.getElementById("count-active").textContent =
    allOutages.filter((o) => o.status === "Active").length;
  document.getElementById("count-repair").textContent =
    allOutages.filter((o) => o.status === "In Repair").length;
  document.getElementById("count-resolved").textContent =
    allOutages.filter((o) => o.status === "Resolved").length;
}

function renderDashboard(allOutages) {
  updateStats(allOutages);

  const selectedFilter = statusFilterEl.value;
  const filtered =
    selectedFilter === "ALL"
      ? allOutages
      : allOutages.filter((o) => o.status === selectedFilter);

  markerLayer.clearLayers();
  ticketListEl.innerHTML = "";

  if (filtered.length === 0) {
    ticketListEl.innerHTML = `<p class="empty-msg">No outage tickets found.</p>`;
    return;
  }

  const bounds = [];

  filtered.forEach((outage) => {
    const color = STATUS_COLORS[outage.status] || "#ef4444";

    const marker = L.circleMarker([outage.latitude, outage.longitude], {
      radius: 9,
      color: "#ffffff",
      weight: 2,
      fillColor: color,
      fillOpacity: 0.9
    }).addTo(markerLayer);

    marker.bindPopup(buildPopupHtml(outage));
    markersById[outage.id] = marker;
    bounds.push([outage.latitude, outage.longitude]);

    const badgeClass = `badge-${outage.status.replace(/\s+/g, "-")}`;
    const card = document.createElement("div");
    card.className = "ticket-card";
    card.innerHTML = `
      <div class="ticket-header">
        <span>Ticket #${outage.id}</span>
        <span class="badge ${badgeClass}">${outage.status}</span>
      </div>
      <div class="ticket-meta">
        Severity: <b>${outage.severity}</b> &bull; Conf: ${(outage.confidence * 100).toFixed(0)}%<br />
        Verified ${outage.verification_count}x &bull; (${outage.latitude.toFixed(5)}, ${outage.longitude.toFixed(5)})
      </div>
    `;

    card.addEventListener("click", () => {
      map.setView([outage.latitude, outage.longitude], 17);
      marker.openPopup();
    });

    ticketListEl.appendChild(card);
  });

  if (!hasCenteredOnce && bounds.length > 0) {
    map.fitBounds(bounds, { padding: [30, 30], maxZoom: 17 });
    hasCenteredOnce = true;
  }
}

async function fetchOutages() {
  try {
    const res = await fetch(`${API_BASE}/api/outages`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    renderDashboard(data);
  } catch (err) {
    ticketListEl.innerHTML = `<p class="empty-msg">Backend offline. Start phase4_backend/app.py on port 5000.</p>`;
  }
}

async function updateStatus(outageId, newStatus) {
  try {
    const res = await fetch(`${API_BASE}/api/outages/${outageId}/status`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status: newStatus })
    });
    if (res.ok) {
      await fetchOutages();
    }
  } catch (err) {
    console.error("Failed to update status:", err);
  }
}

uploadBtn.addEventListener("click", () => uploadInput.click());

closeModalBtn.addEventListener("click", () => {
  detectionModal.classList.add("hidden");
  detectionViewer.innerHTML = "";
});

uploadInput.addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;

  detectionModal.classList.remove("hidden");
  detectionStatus.textContent = `Uploading "${file.name}" and running YOLOv8 detection...`;
  detectionViewer.innerHTML = "";

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch(`${API_BASE}/api/detect`, {
      method: "POST",
      body: formData
    });
    const data = await res.json();

    if (!res.ok) {
      detectionStatus.textContent = `Error: ${data.error || "Detection failed"}`;
      return;
    }

    const mediaUrl = `${API_BASE}${data.output_url}?t=${Date.now()}`;
    detectionStatus.textContent =
      `Done! Flagged ${data.outage_count} "Not Working" detection(s)` +
      (data.max_confidence ? ` (Max Confidence: ${(data.max_confidence * 100).toFixed(1)}%)` : ".");

    if (data.media_type === "image") {
      detectionViewer.innerHTML = `<img src="${mediaUrl}" alt="Detection Result" />`;
    } else {
      detectionViewer.innerHTML = `
        <video controls autoplay muted playsinline>
          <source src="${mediaUrl}" type="video/mp4" />
          Your browser cannot play this video format inline.
        </video>
      `;
    }

    await fetchOutages();
  } catch (err) {
    detectionStatus.textContent = "Failed to connect to Flask backend on port 5000.";
  } finally {
    uploadInput.value = "";
  }
});

window.updateStatus = updateStatus;
statusFilterEl.addEventListener("change", fetchOutages);
refreshBtn.addEventListener("click", fetchOutages);

// Initial load + 5-second live polling
fetchOutages();
setInterval(fetchOutages, 5000);