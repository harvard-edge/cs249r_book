/* Where pages that have moved live now.
 *
 * GitHub Pages answers every missing address on mlsysbook.ai with /404.html,
 * whichever section it belongs to. That page loads this file and sends the
 * reader on when the address is one the book used to have. An address that is
 * not listed here gets the ordinary "not found" page.
 *
 * Tested by site/scripts/test_old_addresses.py, which also checks that each
 * page named here still exists in the source tree.
 */
(function (root) {
  "use strict";

  var DOWNLOADS = "/pdf/";

  // Chapters of the original single-volume book, by folder name.
  var CHAPTERS = {
    introduction: "/vol1/01_introduction/01_introduction.html",
    ml_systems: "/vol1/02_system_paradigms/02_system_paradigms.html",
    workflow: "/vol1/03_ml_lifecycle/03_ml_lifecycle.html",
    data_engineering: "/vol1/04_data_engineering/04_data_engineering.html",
    dl_primer: "/vol1/05_nn_computation/05_nn_computation.html",
    nn_primer: "/vol1/05_nn_computation/05_nn_computation.html",
    dl_architectures: "/vol1/06_nn_architectures/06_nn_architectures.html",
    dnn_architectures: "/vol1/06_nn_architectures/06_nn_architectures.html",
    frameworks: "/vol1/07_frameworks/07_frameworks.html",
    training: "/vol1/08_training/08_training.html",
    efficient_ai: "/vol1/10_model_compression/10_model_compression.html",
    optimizations: "/vol1/10_model_compression/10_model_compression.html",
    hw_acceleration: "/vol1/11_hw_acceleration/11_hw_acceleration.html",
    benchmarking: "/vol1/12_benchmarking/12_benchmarking.html",
    ops: "/vol1/14_ml_ops/14_ml_ops.html",
    ondevice_learning: "/vol2/11_edge_intelligence/11_edge_intelligence.html",
    privacy_security: "/vol2/13_security_privacy/13_security_privacy.html",
    robust_ai: "/vol2/14_robust_ai/14_robust_ai.html",
    sustainable_ai: "/vol2/15_sustainable_ai/15_sustainable_ai.html",
    responsible_ai: "/vol2/16_responsible_ai/16_responsible_ai.html",
    conclusion: "/vol1/16_conclusion/16_conclusion.html"
  };

  var PAGES = {
    "/epub": DOWNLOADS,
    "/references.html": "/vol1/backmatter/references.html",
    "/contents/core/references.html": "/vol1/backmatter/references.html",
    "/contents/backmatter/references.html": "/vol1/backmatter/references.html",
    "/contents/backmatter/glossary.html": "/vol1/backmatter/glossary/glossary.html",
    "/tinytorch/intro.html": "/tinytorch/preface.html",
    "/community.html": "/community/"
  };

  function chapter(name) {
    return Object.prototype.hasOwnProperty.call(CHAPTERS, name) ? CHAPTERS[name] : null;
  }

  // Appendices moved into their own folder and the study sheet list to the top of
  // the volume in December 2026. The pages did not change, so anchors still work.
  function moved(p) {
    var m = p.match(/^\/(vol[1-4])\/(?:contents\/)?(?:\1\/)?(?:backmatter\/appendix_|appendices\/app_[abc]_)([a-z0-9_]+)\.html$/);
    if (m) return "/" + m[1] + "/backmatter/appendix/" + m[2] + ".html";
    m = p.match(/^\/(vol[1-4])\/(?:contents\/)?(?:\1\/)?backmatter\/studysheets\.html$/);
    return m ? "/" + m[1] + "/studysheets.html" : null;
  }

  // The new address for `path`, or null when it is not a known old address.
  function resolve(path) {
    var p = path.replace(/\/{2,}/g, "/").replace(/(.)\/$/, "$1");
    var m;

    if (Object.prototype.hasOwnProperty.call(PAGES, p)) return PAGES[p];
    if (moved(p)) return moved(p);

    // A volume's PDF or EPUB asked for in the wrong folder.
    m = p.match(/\/Machine-Learning-Systems-Vol([1-4])\.(pdf|epub)$/i);
    if (m) {
      var file = "/vol" + m[1] + "/assets/downloads/Machine-Learning-Systems-Vol" +
        m[1] + "." + m[2].toLowerCase();
      return file === p ? DOWNLOADS : file;
    }
    // The single-volume book's files, and download links cut short in transit.
    if (/\/Machine-Learning-Systems\.(pdf|epub)$/i.test(p)) return DOWNLOADS;
    if (/^(\/vol[1-4])?\/assets\/do[a-z]*$/.test(p)) return DOWNLOADS;

    m = p.match(/^\/contents\/core\/([^\/]+)(\/|$)/);
    if (m) return chapter(m[1].replace(/\.html$/, "")) || "/vol1/";

    if (/^\/contents\/labs(\/|$)/.test(p)) return "/kits/";
    if (/^\/contents\/frontmatter\/socratiq(\/|$)/.test(p)) return "/vol1/shared/frontmatter/socratiq/socratiq.html";
    if (/^\/contents\/frontmatter(\/|$)/.test(p)) return "/vol1/frontmatter/about.html";
    if (/^\/contents(\/|$)/.test(p)) return "/vol1/";

    // Volume I chapters under a name they had before (/vol1/ops/ops.html).
    m = p.match(/^\/vol1\/(?:contents\/(?:vol1\/)?)?([a-z_]+)(?:\/\1)?(?:\.html)?$/);
    if (m && m[1] in CHAPTERS && /^\/vol1\//.test(CHAPTERS[m[1]])) return chapter(m[1]);

    return null;
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { resolve: resolve, moved: moved, CHAPTERS: CHAPTERS, PAGES: PAGES };
    return;
  }
  var to = resolve(root.location.pathname);
  if (to && to !== root.location.pathname) {
    // Anchors carry over only when the same page moved; others belonged to the old page.
    root.location.replace(to + (moved(root.location.pathname) ? root.location.hash : ""));
  }
})(typeof window !== "undefined" ? window : this);
