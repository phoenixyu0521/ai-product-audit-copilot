/**
 * 视觉证据 Canvas 渲染器：在真实商品/证明图片上按归一化坐标 [x1, y1, x2, y2] 叠加证据红框与标签。
 */
window.BBoxCanvas = {
  render(canvasEl, imageUrl, evidences, activeIndex = -1) {
    const ctx = canvasEl.getContext("2d");
    const img = new Image();
    img.onload = () => {
      canvasEl.width = img.naturalWidth;
      canvasEl.height = img.naturalHeight;
      ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
      ctx.drawImage(img, 0, 0);

      (evidences || []).forEach((ev, idx) => {
        if (!ev.bbox || ev.bbox.length !== 4) return;
        const [x1, y1, x2, y2] = ev.bbox;
        const px = x1 * canvasEl.width;
        const py = y1 * canvasEl.height;
        const pw = (x2 - x1) * canvasEl.width;
        const ph = (y2 - y1) * canvasEl.height;

        const isActive = idx === activeIndex;
        ctx.save();
        ctx.lineWidth = isActive ? 5 : 3;
        ctx.strokeStyle = isActive ? "#dc2626" : "#2563eb";
        ctx.fillStyle = isActive ? "rgba(220, 38, 38, 0.16)" : "rgba(37, 99, 235, 0.09)";
        ctx.fillRect(px, py, pw, ph);
        ctx.strokeRect(px, py, pw, ph);

        // 角标编号
        const tag = `E${idx + 1}`;
        ctx.font = "bold 20px sans-serif";
        const tw = ctx.measureText(tag).width + 14;
        const ty = Math.max(24, py);
        ctx.fillStyle = isActive ? "#dc2626" : "#2563eb";
        ctx.fillRect(px, ty - 24, tw, 24);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(tag, px + 7, ty - 6);
        ctx.restore();
      });
    };
    img.src = imageUrl;
  },
};
