let lineCtx = document.getElementById("lineChart").getContext("2d");
let heatmapCtx = document.getElementById("heatmapChart").getContext("2d");

let lineChart = new Chart(lineCtx, {
  type: "line",
  data: { labels: [], datasets: [] },
});

let heatmapChart = new Chart(heatmapCtx, {
  type: "bubble",
  data: { datasets: [] },
});

// Fetch counts & update charts
async function updateDashboard() {
  let res = await fetch("/get_counts");
  let counts = await res.json();

  // Update Zone List
  let zoneList = document.getElementById("zoneList");
  zoneList.innerHTML = "";
  for (let [zone, count] of Object.entries(counts)) {
    let li = document.createElement("li");
    li.innerText = `${zone}: ${count}`;
    zoneList.appendChild(li);
  }

  // Update Line Chart
  let labels = Object.keys(counts);
  let values = Object.values(counts);
  lineChart.data.labels = labels;
  lineChart.data.datasets = [{
    label: "People Count",
    data: values,
    borderColor: "orange",
    fill: false
  }];
  lineChart.update();

  // Heatmap
  let heatRes = await fetch("/get_heatmap");
  let heatData = await heatRes.json();
  heatmapChart.data.datasets = [{
    label: "Activity",
    data: heatData.map(d => ({ x: d.x, y: d.y, r: d.value/2 })),
    backgroundColor: "rgba(255,0,0,0.4)"
  }];
  heatmapChart.update();
}

setInterval(updateDashboard, 3000);
