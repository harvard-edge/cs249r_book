import { FlashCard } from "./spaced-repetition.js";
import { resolveChapterTaxonomy, TAXONOMY_SUBJECTS } from "../../../../shared/taxonomy-map.js";
import { extractReadableBookText } from "../../utils/textExtractor.js";

// Returns the first sentence of the text that follows a heading without
// duplicating MathJax assistive MML or splitting on decimals / abbreviations.
function firstSentenceAfter(el) {
  let node = el ? el.nextElementSibling : null;
  while (node && !/^H[1-3]$/.test(node.tagName)) {
    const p = node.tagName === "P" ? node : node.querySelector?.("p");
    const text = (p ? extractReadableBookText(p) : "").replace(/\s+/g, " ").trim();
    if (text.length >= 24) {
      const [first] = text.split(/(?<=[.!?])\s+(?=[A-Z0-9"$])/);
      return (first || text).trim().slice(0, 240);
    }
    node = node.nextElementSibling;
  }
  return "";
}

// Makes three cards about the open chapter, for a reader without any deck. Returns
// {slug, volume, deck, cards}, or null when the page is not a chapter of the book.
export function buildStarterDeck(url = window.location.href) {
  const tax = resolveChapterTaxonomy(url);
  const source = /^(vol(\d+))\/(\d+)_/.exec(tax?.slug || "");
  if (!source) return null;
  const chapterTitle = tax.title || tax.slug;
  // The number names the volume and chapter, and is above any textbook chapter.
  const deck = {
    chapter: 10000 + Number(source[2]) * 100 + Number(source[3]),
    title: "Vol. " + source[2] + " · " + chapterTitle,
  };
  const subjectsList = Array.isArray(tax.subjects) && tax.subjects.length ? tax.subjects.join(", ") : tax.primaryGroup;
  const isVol1Intro = tax.volume === "vol1" && /\bIntroduction\b/i.test(chapterTitle);

  let starterPairs;
  if (isVol1Intro) {
    starterPairs = [
      {
        q: `What are the three dimensions of the D·A·M taxonomy in ${chapterTitle}, and how do they interact?`,
        a: `Data (D: samples per task and bytes moved), Algorithm (A: operations per sample), and Machine (M: execution time and energy per operation). Every ML systems decision couples all three dimensions.`,
        tags: ["taxonomy", "DAM"],
      },
      {
        q: `State the Iron Law of ML Systems performance and explain its three terms.`,
        a: `End-to-end execution time is the sum of data movement time (D_vol / BW_eff), effective compute time (O_alg / (R_peak × η)), and coordination/synchronization overhead (T_sync).`,
        tags: ["iron-law", "performance"],
      },
      {
        q: `Where does ${chapterTitle} sit in the ML Systems Taxonomy (F/S/P/Q/T)?`,
        a: `Primary group: ${tax.primaryGroup} — ${tax.groupTitle} (subject areas: ${subjectsList}). It defines the foundational system invariants that constrain downstream stack (S), lifecycle (P), and quality (Q) design choices.`,
        tags: ["taxonomy", tax.primaryGroup],
      },
    ];
  } else {
    const h2Nodes = Array.from(document.querySelectorAll("main h2, article h2"));
    const calloutDef = document.querySelector("main .callout-definition, article .callout-definition");
    const titleEl = calloutDef?.querySelector("summary, .callout-title-container, .callout-header, strong");
    const bodyEl = calloutDef?.querySelector(".callout-body-container p, p");
    const calloutTitle = (titleEl ? extractReadableBookText(titleEl, { includeClosedDetails: true }) : "").replace(/\s+/g, " ").trim();
    const calloutBody = (bodyEl ? extractReadableBookText(bodyEl, { includeClosedDetails: true }) : "").replace(/\s+/g, " ").trim();
    const sec1Node = h2Nodes[0] || null;
    const sec2Node = h2Nodes[1] || h2Nodes[0] || null;
    const sec1Title = (sec1Node ? extractReadableBookText(sec1Node) : "").replace(/\s+/g, " ").trim() || chapterTitle;
    const sec2Title = (sec2Node ? extractReadableBookText(sec2Node) : "").replace(/\s+/g, " ").trim() || chapterTitle;
    const sec1Summary = (calloutTitle && calloutBody)
      ? `${calloutTitle}: ${calloutBody}`
      : (firstSentenceAfter(sec1Node) || `${sec1Title} establishes the core concepts for ${chapterTitle} (${tax.primaryGroup} · ${tax.groupTitle}).`);
    const sec2Summary = firstSentenceAfter(sec2Node) || `${sec2Title} analyzes the concrete systems mechanisms and constraints in ${chapterTitle}.`;
    const subjectDetails = (Array.isArray(tax.subjects) ? tax.subjects : [])
      .map((code) => {
        const info = TAXONOMY_SUBJECTS?.[code];
        if (!info) return code;
        const label = info.name || info.title || '';
        const detail = info.areaName || info.summary || info.focus || '';
        return label && detail ? `${code} (${label}: ${detail})` : label ? `${code} (${label})` : code;
      })
      .join("; ");

    starterPairs = [
      {
        q: calloutTitle
          ? `How does ${chapterTitle} define "${calloutTitle}" in section "${sec1Title}"?`
          : `What core concept does section "${sec1Title}" introduce in ${chapterTitle}?`,
        a: sec1Summary,
        tags: ["section", tax.primaryGroup],
      },
      {
        q: `What key mechanism is examined in section "${sec2Title}" of ${chapterTitle}?`,
        a: sec2Summary,
        tags: ["section", tax.primaryGroup],
      },
      {
        q: `Which ML Systems Taxonomy (F/S/P/Q/T) subject areas does ${chapterTitle} cover?`,
        a: `Primary group: ${tax.primaryGroup} — ${tax.groupTitle}. Subject coverage: ${subjectDetails || subjectsList}.`,
        tags: ["taxonomy", tax.primaryGroup],
      },
    ];
  }

  const cards = starterPairs.map(({ q, a, tags }) => Object.assign(new FlashCard(q, a), { chapter: deck.chapter, tags }));
  return { slug: tax.slug, volume: tax.volume, deck, cards };
}
