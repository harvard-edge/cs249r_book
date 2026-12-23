// Renders Mermaid diagrams for chat answers and progress reports, and decides
// whether a question mentions a diagram (containsWordReference).

import mermaid from "mermaid";
import DOMPurify from "dompurify";

// Diagram source comes from model output: strict mode encodes labels and
// disables click handlers, and SVG text labels need no HTML foreignObject.
// The streamdown renderer uses the same security and label settings, so it does
// not matter which module initializes Mermaid first.
mermaid.initialize({
  startOnLoad: false,
  theme: "default",
  securityLevel: "strict",
  htmlLabels: false,
  flowchart: {
    htmlLabels: false,
    curve: "basis",
  },
  xyChart: {
    width: 320,
    height: 500
  },
  quadrantChart: {
    width: 320,
    height: 500,
    titlePadding: 10,
    quadrantPadding: 5
  }
});

// Repairs for common syntax mistakes in model output. renderMermaidDiagram
// applies only the xyChart and quadrantChart sets.
const commonFixes = {
  classDiagram: {
    patterns: [
      { 
        find: /^(\s*class\s+\w+)(?!\s*{)/gm,
        replace: '$1 {'
      },
      {
        find: /(\w+)\s*--\s*(\w+)\s*:/g,
        replace: '$1 --> $2 :'
      },
      // "+method : type" becomes "+method() type".
      {
        find: /([+-])(\w+)\s*:\s*(\w+)/g,
        replace: '$1$2() $3'
      },
      // "+method(name : type) : result" becomes "+method(name : type) result".
      {
        find: /([+-])(\w+)\((\w+)\s*:\s*(\w+)\)\s*:\s*(\w+)/g,
        replace: '$1$2($3 : $4) $5'
      },
      // Close a class body that runs into the next class.
      {
        find: /(class\s+\w+\s*{[^}]*?)(?=\s*class|\s*$)/g,
        replace: '$1\n}'
      },
      {
        find: /(\s*)([\+\-])(\w+)/g,
        replace: '$1$2 $3'
      },
      {
        find: /\)\s*:(\w+)/g,
        replace: ') $1'
      }
    ]
  },
  flowchart: {
    patterns: [
      {
        find: /(--)(?!>)/g,
        replace: '-->'
      }
    ]
  },
  xyChart: {
    patterns: [
      {
        find: /xychart(?!-beta)/g,
        replace: 'xychart-beta'
      }
    ]
  },
  quadrantChart: {
    patterns: []
  }
};

// Accepts plain Mermaid source, or Markdown with a ```mermaid block and an
// optional $$caption$$. Returns { success, element, svg, code, caption } or
// { success: false, error }. It does not throw.
export const renderMermaidDiagram = async (text) => {
  try {
    const id = `mermaid-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
    
    const isMermaidSyntax = text.includes('```mermaid');
    let code, caption;

    if (isMermaidSyntax) {
      const mermaidMatch = text.match(/```mermaid\s*([\s\S]*?)```/);
      const captionMatch = text.match(/\$\$([\s\S]*?)\$\$/);
      
      code = mermaidMatch ? mermaidMatch[1].trim() : '';
      caption = captionMatch ? captionMatch[1].trim() : '';
    } else {
      code = text.trim();
    }

    if (!code) {
      throw new Error('No valid mermaid code found');
    }

    if (code.includes('quadrantChart')) {
      code = applyFixes(code, commonFixes.quadrantChart);
    } else if (code.includes('xychart')) {
      code = applyFixes(code, commonFixes.xyChart);
    }

    try {
      await mermaid.parse(code);
    } catch (parseError) {
      throw parseError;
    }
    
    const { svg } = await mermaid.render(id, code);
    
    const figure = document.createElement("figure");
    figure.className = "mermaid-figure";
    figure.style.cssText = `
      margin: 1em 0;
      display: flex;
      flex-direction: column;
      align-items: center;
      background: #f8f9fa;
      padding: 1em;
      border-radius: 4px;
      width: 320px;
    `;

    const diagramContainer = document.createElement("div");
    diagramContainer.className = "mermaid-diagram zoomable-image";
    const safeSvg = DOMPurify.sanitize(svg, {
      USE_PROFILES: { svg: true, svgFilters: true },
    });
    diagramContainer.innerHTML = safeSvg;
    figure.appendChild(diagramContainer);

    if (caption) {
      const figcaption = document.createElement("figcaption");
      figcaption.textContent = caption;
      figcaption.style.cssText = `
        margin-top: 0.5em;
        text-align: left;
        color: #666;
        width: 100%;
      `;
      figure.appendChild(figcaption);
    }

    return { 
      success: true, 
      element: figure, 
      svg: safeSvg,
      code,
      caption 
    };
  } catch (error) {
    console.error("Error in renderMermaidDiagram:", error);
    return { 
      success: false, 
      error: error.message 
    };
  }
};

export const renderMermaidFlow = renderMermaidDiagram;

function applyFixes(code, patterns) {
  if (!patterns || !patterns.patterns) return code;
  
  let fixedCode = code;
  patterns.patterns.forEach(pattern => {
    fixedCode = fixedCode.replace(pattern.find, pattern.replace);
  });
  return fixedCode;
}

// True if the text contains any keyword, even as part of a longer word.
export function containsWordReference(text, keywords = KEYWORDS) {
  const lowerCaseText = text.toLowerCase();
  const foundKeywords = [];

  for (const keyword of keywords) {
    // Whole-word matches are tried first.
    const exactRegex = new RegExp(`\\b${keyword.toLowerCase()}\\b`, 'g');
    const exactMatches = lowerCaseText.match(exactRegex);
    
    if (exactMatches) {
      foundKeywords.push({
        keyword: keyword,
        count: exactMatches.length,
        matches: exactMatches,
        type: 'exact'
      });
      continue;
    }

    // Otherwise look for the keyword inside other words, such as plurals.
    const partialRegex = new RegExp(keyword.toLowerCase(), 'g');
    const partialMatches = lowerCaseText.match(partialRegex);
    
    if (partialMatches) {
      foundKeywords.push({
        keyword: keyword,
        count: partialMatches.length,
        matches: partialMatches,
        type: 'partial'
      });
    }
  }

  return foundKeywords.length > 0;
}

// Partial matches count, so "er" also matches words such as "number".
const KEYWORDS = [
  "diagram",
  "flowchart",
  "sequence",
  "class",
  "er",
  "graph",
  "mindmap",
  "timeline",
  "gantt"
];
