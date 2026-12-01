// Shared site script: dark-theme switch and the CV link (shown only once cv.pdf exists).
(function () {
  var root = document.documentElement;

  var btn = document.querySelector(".theme-toggle");
  var mq = window.matchMedia("(prefers-color-scheme: dark)");
  function isDark() { return root.dataset.theme ? root.dataset.theme === "dark" : mq.matches; }
  function sync() { if (btn) btn.setAttribute("aria-pressed", String(isDark())); }
  if (btn) btn.addEventListener("click", function () {
    var next = isDark() ? "light" : "dark";
    root.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch (e) {}
    sync();
  });
  if (mq.addEventListener) mq.addEventListener("change", sync);
  sync();

  // CV: links marked data-cv stay hidden until cv.pdf is actually published, so there is never a broken link.
  var cv = document.querySelectorAll("[data-cv]");
  if (cv.length && window.fetch && location.protocol !== "file:") {
    fetch(cv[0].getAttribute("href"), { method: "HEAD" })
      .then(function (r) { if (r.ok) cv.forEach(function (a) { a.hidden = false; }); })
      .catch(function () {});
  }
})();
