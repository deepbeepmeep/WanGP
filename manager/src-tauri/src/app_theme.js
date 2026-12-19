// Gradio's initial HTML follows the OS until its JS reads __theme. Match
// its loading colors on the first frame and leave the mounted UI to Gradio.
(() => {
  const theme = new URL(location.href).searchParams.get("__theme");
  if (window !== window.top || !["dark", "light"].includes(theme)) return;
  const paint = () => {
    const style = document.createElement("style");
    const suffix = theme === "dark" ? "-dark" : "";
    style.textContent = `html body:not(:has(.gradio-container)) {
      background: var(--bg${suffix});
      color: var(--col${suffix});
    }`;
    document.documentElement.append(style);
  };
  requestAnimationFrame(() => {
    if (document.documentElement) paint();
    else document.addEventListener("DOMContentLoaded", paint, {once:true});
  });
})();
