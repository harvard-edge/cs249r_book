/* Original chapter artwork with inspectable, endpoint-driven systems state. */
(() => {
'use strict';
const spec = {
  "viewBox": "0 0 740 440",
  "asset": "fig-vol3-occ-worktrees.svg",
  "question": "Why can a checked private change still fail publication?",
  "intro": "Trace 12 guarded publication steps across private worktrees to see why stale dependencies and concurrent head updates require revalidation and fresh candidate checks.",
  "scope": "The caller starts from h0 while an interface change advances the shared head to h1. Panel (b) illustrates why two textually compatible edits can still disagree. Panel (c) follows the protected publication attempts for the revised caller commit c2 and the later merge candidate c3.",
  "purpose": "Make semantic staleness, exact-candidate evidence, and failed compare-and-swap visible before successful revalidation and publication.",
  "guard": "Textual merge success does not establish semantic correctness. Checks apply to the exact candidate they examined. If the publication guard fails, the service withdraws the task. The atomic update requires the target head to match the captured head. A moved head requires revalidation. If the update outcome is uncertain, the service reconciles it against the repository log before retrying. Worktrees isolate files, not tool execution authority or external effects.",
  "slots": {
    "shared": {
      "x": 180,
      "y": 75,
      "width": 255,
      "font": 12
    },
    "interface": {
      "x": 102,
      "y": 160,
      "width": 118,
      "font": 11
    },
    "caller": {
      "x": 258,
      "y": 160,
      "width": 118,
      "font": 11
    },
    "base": {
      "x": 400,
      "y": 66,
      "width": 90,
      "font": 11
    },
    "head": {
      "x": 550,
      "y": 66,
      "width": 90,
      "font": 11
    },
    "worker": {
      "x": 530,
      "y": 195,
      "width": 110,
      "font": 11
    },
    "candidate": {
      "x": 660,
      "y": 195,
      "width": 110,
      "font": 11
    },
    "revalidate": {
      "x": 88,
      "y": 324,
      "width": 104,
      "font": 10
    },
    "build": {
      "x": 226,
      "y": 324,
      "width": 104,
      "font": 10
    },
    "checks": {
      "x": 364,
      "y": 324,
      "width": 104,
      "font": 10
    },
    "cas": {
      "x": 510,
      "y": 324,
      "width": 120,
      "font": 10
    },
    "published": {
      "x": 644,
      "y": 324,
      "width": 82,
      "font": 10
    },
    "loop": {
      "x": 299,
      "y": 268,
      "width": 270,
      "font": 11
    }
  },
  "defaults": {},
  "fields": [
    "Candidate identity",
    "Checks bound to",
    "Captured head",
    "Current target head",
    "Publication",
    "Isolation"
  ],
  "states": [
    {
      "label": "Isolate private edits from publication",
      "description": "At step 1 of 12 in Panel (a), the interface worker and caller worker check out linked Git worktrees from base revision h0 over shared repository storage. Each worktree isolates working files, index, and HEAD, while the dashed amber sandbox around each worktree enforces execution and write boundaries.",
      "text": {
        "shared": "shared target: h0",
        "interface": "interface revision h0",
        "caller": "private caller from h0",
        "base": "h_base = h0",
        "head": "h_head = h0",
        "worker": "private worker w1",
        "candidate": "candidate none",
        "revalidate": "not yet revalidated",
        "build": "no candidate",
        "checks": "not yet checked",
        "cas": "awaiting capture",
        "published": "not published",
        "loop": "checks belong to an exact candidate"
      },
      "values": [
        "none (editing in worktree)",
        "No evidence",
        "No active publication attempt",
        "h0",
        "Unpublished (private worktrees at h0)",
        "Private worktree; separate sandbox"
      ],
      "facts": {
        "candidate": "none",
        "checked_candidate": null,
        "expected_head": null,
        "target_head": "h0",
        "compared_head": null,
        "guard": false,
        "published": false,
        "head_moved": false,
        "textually_clean": false,
        "private_worktree_is_sandbox": false
      },
      "camera": [
        180,
        120
      ]
    },
    {
      "label": "Advance the shared interface",
      "description": "In Panel (b), the interface worker publishes commit h1 along the top arrow (interface change), advancing the shared target head from h0 to h1 while the caller worker w1 continues editing against the older interface contract at h_base = h0.",
      "text": {
        "shared": "shared target: h1",
        "interface": "interface revision h1",
        "caller": "private caller from h0",
        "base": "h_base = h0",
        "head": "h_head = h1",
        "worker": "private worker w1",
        "candidate": "candidate none",
        "revalidate": "not yet revalidated",
        "build": "no candidate",
        "checks": "not yet checked",
        "cas": "awaiting capture",
        "published": "not published",
        "loop": "checks belong to an exact candidate"
      },
      "values": [
        "none",
        "No evidence",
        "No active publication attempt",
        "h1 (interface changed)",
        "Unpublished (caller dependency stale vs h1)",
        "Private worktree; separate sandbox"
      ],
      "facts": {
        "candidate": "none",
        "checked_candidate": null,
        "expected_head": null,
        "target_head": "h1",
        "compared_head": null,
        "guard": false,
        "published": false,
        "head_moved": false,
        "textually_clean": false,
        "private_worktree_is_sandbox": false
      },
      "camera": [
        130,
        120
      ],
      "motion": {
        "label": "h1",
        "route": [
          [
            180,
            75
          ],
          [
            400,
            90
          ],
          [
            550,
            90
          ]
        ],
        "role": "memory",
        "lock_camera": false
      }
    },
    {
      "label": "Request a caller revision",
      "description": "The edits touch different files, so the hypothetical merge in panel (b) would be textually clean. The integration service captures h1 and finds that w1 depends on the old interface at h0. Gate 1 returns a revision request before the service builds a candidate.",
      "text": {
        "shared": "shared target: h1",
        "interface": "interface revision h1",
        "caller": "private caller from h0",
        "base": "h_base = h0",
        "head": "h_head = h1",
        "worker": "private worker w1",
        "candidate": "merge preview",
        "revalidate": "dependency stale",
        "build": "no candidate",
        "checks": "not yet checked",
        "cas": "head captured: h1",
        "published": "not published",
        "loop": "head moved: revalidate"
      },
      "values": [
        "None built",
        "No evidence",
        "h1 (captured for attempt 1)",
        "h1",
        "Revision requested at Gate 1",
        "Private worktree; separate sandbox"
      ],
      "facts": {
        "candidate": "none",
        "checked_candidate": null,
        "expected_head": "h1",
        "target_head": "h1",
        "compared_head": null,
        "guard": false,
        "published": false,
        "head_moved": false,
        "textually_clean": true,
        "private_worktree_is_sandbox": false
      },
      "camera": [
        88,
        310
      ],
      "motion": {
        "label": "stale read",
        "route": [
          [
            530,
            146
          ],
          [
            400,
            100
          ],
          [
            88,
            290
          ]
        ],
        "role": "state",
        "lock_camera": false
      }
    },
    {
      "label": "Revalidate the revised patch",
      "description": "The caller worker revises its patch on h1 and returns commit c2 with an updated dependency receipt. For the new attempt, the integration service captures h1 and verifies the dependencies declared by that receipt.",
      "text": {
        "shared": "shared target: h1",
        "interface": "interface revision h1",
        "caller": "revised caller on h1",
        "base": "revised base h1",
        "head": "h_head = h1",
        "worker": "caller commit c2",
        "candidate": "selection pending",
        "revalidate": "revalidated h1",
        "build": "no candidate",
        "checks": "not yet checked",
        "cas": "CAS expects h1",
        "published": "not published",
        "loop": "head moved: revalidate"
      },
      "values": [
        "None selected (revised c2 submitted)",
        "No evidence",
        "h1 (captured for attempt 2)",
        "h1",
        "Gate 1 passed at h1",
        "Private worktree; separate sandbox"
      ],
      "facts": {
        "candidate": "none",
        "checked_candidate": null,
        "expected_head": "h1",
        "target_head": "h1",
        "compared_head": null,
        "guard": false,
        "published": false,
        "head_moved": false,
        "textually_clean": true,
        "private_worktree_is_sandbox": false
      },
      "camera": [
        88,
        310
      ],
      "motion": {
        "label": "receipt",
        "route": [
          [
            530,
            146
          ],
          [
            410,
            101
          ],
          [
            88,
            290
          ]
        ],
        "role": "state",
        "lock_camera": false
      }
    },
    {
      "label": "Select c2 for the captured head",
      "description": "The worker based its revised commit c2 on h1. Since the captured target still equals that base, Gate 2 selects c2 directly as the fast-forward candidate. Protected checks must now evaluate that exact commit.",
      "text": {
        "shared": "shared target: h1",
        "interface": "interface revision h1",
        "caller": "revised caller on h1",
        "base": "revised base h1",
        "head": "h_head = h1",
        "worker": "caller commit c2",
        "candidate": "candidate c2",
        "revalidate": "revalidated h1",
        "build": "c2 on h1",
        "checks": "not yet checked",
        "cas": "CAS expects h1",
        "published": "not published",
        "loop": "checks belong to an exact candidate"
      },
      "values": [
        "c2 (fast-forward candidate on h1)",
        "No evidence (c2 unchecked)",
        "h1",
        "h1",
        "Gate 2 complete; awaiting Gate 3 checks",
        "Private worktree; separate sandbox"
      ],
      "facts": {
        "candidate": "c2",
        "checked_candidate": null,
        "expected_head": "h1",
        "target_head": "h1",
        "compared_head": null,
        "guard": false,
        "published": false,
        "head_moved": false,
        "textually_clean": true,
        "private_worktree_is_sandbox": false
      },
      "camera": [
        226,
        310
      ],
      "motion": {
        "label": "c2",
        "route": [
          [
            88,
            308
          ],
          [
            226,
            308
          ],
          [
            660,
            160
          ]
        ],
        "role": "state",
        "lock_camera": false
      }
    },
    {
      "label": "Check that exact candidate c2",
      "description": "At Panel (c) Gate 3 (3 checks), the protected assessment sandbox runs acceptance tests directly on commit hash c2. The resulting verification receipt is cryptographically bound to exact candidate c2 at captured head h1.",
      "text": {
        "shared": "shared target: h1",
        "interface": "interface revision h1",
        "caller": "revised caller on h1",
        "base": "revised base h1",
        "head": "h_head = h1",
        "worker": "caller commit c2",
        "candidate": "candidate c2",
        "revalidate": "revalidated h1",
        "build": "c2 on h1",
        "checks": "checks(c2) retained",
        "cas": "CAS expects h1",
        "published": "not published",
        "loop": "checks belong to an exact candidate"
      },
      "values": [
        "c2",
        "c2 (verified at captured h1)",
        "h1",
        "h1",
        "Gate 3 passed for c2; ready for Gate 4 CAS",
        "Private worktree; separate sandbox"
      ],
      "facts": {
        "candidate": "c2",
        "checked_candidate": "c2",
        "expected_head": "h1",
        "target_head": "h1",
        "compared_head": null,
        "guard": false,
        "published": false,
        "head_moved": false,
        "textually_clean": true,
        "private_worktree_is_sandbox": false
      },
      "camera": [
        364,
        310
      ],
      "motion": {
        "label": "checks(c2)",
        "route": [
          [
            226,
            308
          ],
          [
            364,
            308
          ]
        ],
        "role": "state",
        "lock_camera": false
      }
    },
    {
      "label": "Move the target head during review",
      "description": "While the checks on c2 finish, a concurrent writer advances the shared target from h1 to h2. The checks still describe c2. Gate 4 must compare the captured h1 with the live target.",
      "text": {
        "shared": "shared target: h2",
        "interface": "interface revision h2",
        "caller": "revised caller on h1",
        "base": "revised base h1",
        "head": "h_head = h2",
        "worker": "caller commit c2",
        "candidate": "candidate c2",
        "revalidate": "revalidated h1",
        "build": "c2 on h1",
        "checks": "checks(c2) retained",
        "cas": "CAS expects h1",
        "published": "not published",
        "loop": "head moved: revalidate"
      },
      "values": [
        "c2",
        "c2 (bound to old head h1)",
        "h1 (stale expected head)",
        "h2 (advanced concurrently)",
        "Target moved to h2 before CAS",
        "Private worktree; separate sandbox"
      ],
      "facts": {
        "candidate": "c2",
        "checked_candidate": "c2",
        "expected_head": "h1",
        "target_head": "h2",
        "compared_head": null,
        "guard": false,
        "published": false,
        "head_moved": true,
        "textually_clean": true,
        "private_worktree_is_sandbox": false
      },
      "camera": [
        510,
        140
      ],
      "motion": {
        "label": "h2",
        "route": [
          [
            400,
            90
          ],
          [
            550,
            90
          ]
        ],
        "role": "memory",
        "lock_camera": false
      }
    },
    {
      "label": "Return to validation after the head moves",
      "description": "At Gate 4, the publication guard holds, but the compare-and-swap finds h2 instead of the expected head h1. The target remains at h2, and the service returns to Gate 1 to revalidate dependencies.",
      "text": {
        "shared": "shared target: h2",
        "interface": "interface revision h2",
        "caller": "revised caller on h1",
        "base": "revised base h1",
        "head": "h_head = h2",
        "worker": "caller commit c2",
        "candidate": "candidate c2",
        "revalidate": "revalidated h1",
        "build": "c2 on h1",
        "checks": "checks(c2) retained",
        "cas": "expected h1, found h2",
        "published": "not published",
        "loop": "head moved: revalidate"
      },
      "values": [
        "c2 (unpublished)",
        "c2",
        "h1",
        "h2",
        "Head moved at Gate 4. Return to Gate 1.",
        "Private worktree; separate sandbox"
      ],
      "facts": {
        "candidate": "c2",
        "checked_candidate": "c2",
        "expected_head": "h1",
        "target_head": "h2",
        "compared_head": "h2",
        "guard": true,
        "published": false,
        "head_moved": true,
        "textually_clean": true,
        "private_worktree_is_sandbox": false
      },
      "camera": [
        535,
        180
      ],
      "motion": {
        "label": "head moved",
        "route": [
          [
            364,
            308
          ],
          [
            510,
            308
          ]
        ],
        "role": "fault",
        "lock_camera": false
      }
    },
    {
      "label": "Revalidate against the new target h2",
      "description": "The service captures the new target h2. In this example, the intervening change leaves the revised caller’s declared dependencies valid. Gate 1 can advance to construction of a new candidate on h2.",
      "text": {
        "shared": "shared target: h2",
        "interface": "interface revision h2",
        "caller": "revised caller on h1",
        "base": "revised base h1",
        "head": "h_head = h2",
        "worker": "caller commit c2",
        "candidate": "candidate c2",
        "revalidate": "revalidated h2",
        "build": "c2 on h1",
        "checks": "checks(c2) retained",
        "cas": "CAS expects h2",
        "published": "not published",
        "loop": "head moved: revalidate"
      },
      "values": [
        "c2 (superseded)",
        "c2 (historical only)",
        "h2 (captured for attempt 3)",
        "h2",
        "Gate 1 revalidated at h2",
        "Private worktree; separate sandbox"
      ],
      "facts": {
        "candidate": "c2",
        "checked_candidate": "c2",
        "expected_head": "h2",
        "target_head": "h2",
        "compared_head": null,
        "guard": false,
        "published": false,
        "head_moved": false,
        "textually_clean": true,
        "private_worktree_is_sandbox": false
      },
      "camera": [
        88,
        310
      ],
      "motion": {
        "label": "head h2",
        "route": [
          [
            510,
            290
          ],
          [
            510,
            274
          ],
          [
            88,
            274
          ],
          [
            88,
            289
          ]
        ],
        "role": "fault",
        "lock_camera": false
      }
    },
    {
      "label": "Build a fresh candidate c3",
      "description": "The captured head h2 differs from the revised caller’s base h1. Gate 2 now stages the merge of h2 and the caller commit c2, producing c3. The earlier evidence names c2, so the protected checks must run on c3.",
      "text": {
        "shared": "shared target: h2",
        "interface": "interface revision h2",
        "caller": "revised caller on h1",
        "base": "revised base h1",
        "head": "h_head = h2",
        "worker": "caller commit c2",
        "candidate": "candidate c3",
        "revalidate": "revalidated h2",
        "build": "c3 on h2",
        "checks": "checks(c2) retained",
        "cas": "CAS expects h2",
        "published": "not published",
        "loop": "checks belong to an exact candidate"
      },
      "values": [
        "c3 (built on captured h2)",
        "c2 (does not cover c3)",
        "h2",
        "h2",
        "Gate 2 built c3; requires fresh Gate 3 checks",
        "Private worktree; separate sandbox"
      ],
      "facts": {
        "candidate": "c3",
        "checked_candidate": "c2",
        "expected_head": "h2",
        "target_head": "h2",
        "compared_head": null,
        "guard": false,
        "published": false,
        "head_moved": false,
        "textually_clean": true,
        "private_worktree_is_sandbox": false
      },
      "camera": [
        226,
        310
      ],
      "motion": {
        "label": "build c3",
        "route": [
          [
            88,
            308
          ],
          [
            226,
            308
          ]
        ],
        "role": "state",
        "lock_camera": false
      }
    },
    {
      "label": "Check that exact fresh candidate c3",
      "description": "At Gate 3 (3 checks), the assessment sandbox evaluates exact candidate c3, producing fresh verification evidence checks(c3) bound to commit c3 and captured head h2.",
      "text": {
        "shared": "shared target: h2",
        "interface": "interface revision h2",
        "caller": "revised caller on h1",
        "base": "revised base h1",
        "head": "h_head = h2",
        "worker": "caller commit c2",
        "candidate": "candidate c3",
        "revalidate": "revalidated h2",
        "build": "c3 on h2",
        "checks": "checks(c3) bound · pass",
        "cas": "CAS expects h2",
        "published": "not published",
        "loop": "checks belong to an exact candidate"
      },
      "values": [
        "c3",
        "c3 (verified at captured h2)",
        "h2",
        "h2",
        "Gate 3 passed for c3; ready for Gate 4 CAS",
        "Private worktree; separate sandbox"
      ],
      "facts": {
        "candidate": "c3",
        "checked_candidate": "c3",
        "expected_head": "h2",
        "target_head": "h2",
        "compared_head": null,
        "guard": false,
        "published": false,
        "head_moved": false,
        "textually_clean": true,
        "private_worktree_is_sandbox": false
      },
      "camera": [
        364,
        310
      ],
      "motion": {
        "label": "checks(c3)",
        "route": [
          [
            226,
            308
          ],
          [
            364,
            308
          ]
        ],
        "role": "state",
        "lock_camera": false
      }
    },
    {
      "label": "Publish only the checked candidate at the captured head",
      "description": "At Gate 4 (4 atomic update), update-ref verifies that the target head still equals expected h2 while the publication guard confirms active authority and checks(c3), atomically advancing the shared target to c3 (published with evidence).",
      "text": {
        "shared": "shared target: c3",
        "interface": "interface revision h2",
        "caller": "revised caller on h1",
        "base": "revised base h1",
        "head": "merge parent h2",
        "worker": "caller commit c2",
        "candidate": "candidate c3",
        "revalidate": "revalidated h2",
        "build": "c3 on h2",
        "checks": "checks(c3) bound · pass",
        "cas": "CAS h2 → c3: passed",
        "published": "published c3",
        "loop": "checks belong to an exact candidate"
      },
      "values": [
        "c3",
        "c3",
        "h2",
        "c3 (atomic ref update succeeded)",
        "c3 published with evidence",
        "Private worktree; separate sandbox"
      ],
      "facts": {
        "candidate": "c3",
        "checked_candidate": "c3",
        "expected_head": "h2",
        "target_head": "c3",
        "compared_head": "h2",
        "guard": true,
        "published": true,
        "head_moved": false,
        "textually_clean": true,
        "private_worktree_is_sandbox": false
      },
      "camera": [
        610,
        180
      ],
      "motion": {
        "label": "publish c3",
        "route": [
          [
            364,
            308
          ],
          [
            510,
            308
          ],
          [
            644,
            308
          ]
        ],
        "role": "memory",
        "lock_camera": false
      }
    }
  ],
  "name": "original-v3-occ-worktrees"
};
const NS='http://www.w3.org/2000/svg';
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons[spec.name]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 const svg=context.verifiedArtwork.cloneNode(true),vb=svg.viewBox.baseVal;
 if(svg.getAttribute('viewBox')!==spec.viewBox)throw Error('Unreviewed original diagram geometry');
 root.classList.add(spec.name);svg.setAttribute('role','img');svg.setAttribute('aria-label',spec.question+' Original chapter diagram with synchronized state.');
 const node=(tag,a={},text)=>{const n=document.createElementNS(NS,tag);Object.entries(a).forEach(([k,v])=>n.setAttribute(k,String(v)));if(text!==undefined)n.textContent=text;return n;};
 const textNodes=[...svg.querySelectorAll('text')],bindings={};
 for(const [key,b]of Object.entries(spec.slots)){const matches=textNodes.filter(n=>Number(n.getAttribute('x'))===b.x&&Number(n.getAttribute('y'))===b.y);if(matches.length!==1)throw Error('Original slot changed: '+key);bindings[key]={node:matches[0],original:matches[0].innerHTML,font:matches[0].getAttribute('font-size'),fill:matches[0].getAttribute('fill'),weight:matches[0].getAttribute('font-weight')};}
 // The source graph depicts the first attempt. Its edges must follow the revised
 // caller once the lesson moves from a stale read to direct selection and merge.
 const graph = {
   title: svg.querySelector('text[x="382"][y="28"]'),
   stale: svg.querySelector('path[d^="M530,146 C"]'),
   staleLabel: svg.querySelector('text[x="465"][y="145"]'),
   targetEdge: svg.querySelector('path[d="M414,90 H535"]'),
   targetChange: svg.querySelector('text[x="475"][y="82"]'),
   fromHead: svg.querySelector('path[d="M564,90 H660 V145"]'),
   fromWorker: svg.querySelector('path[d="M544,160 H645"]'),
   selection: svg.querySelector('text[x="595"][y="151"]')
 };
 function updateGraph(index) {
   const revised = index >= 3;
   const moved = index >= 6;
   const merge = index >= 9;
   const preview = index === 2;
   graph.title.textContent = revised ? '(b) Revised caller and candidate' : '(b) Clean merge, stale dependency';
   graph.stale.style.visibility = graph.staleLabel.style.visibility = index === 1 || preview ? 'visible' : 'hidden';
   graph.targetEdge.style.visibility = graph.targetChange.style.visibility = (index === 1 || preview || moved) ? 'visible' : 'hidden';
   graph.targetChange.textContent = moved ? 'concurrent update' : 'interface change';
   graph.fromHead.style.visibility = preview || merge ? 'visible' : 'hidden';
   graph.fromWorker.style.visibility = graph.selection.style.visibility = preview || index >= 4 ? 'visible' : 'hidden';
   graph.selection.textContent = preview ? 'merge preview' : merge ? 'staged merge' : 'select c2';
 }
 const circles=[...svg.querySelectorAll('circle')].map(n=>({n,fill:n.getAttribute('fill'),stroke:n.getAttribute('stroke'),'stroke-width':n.getAttribute('stroke-width')}));
 const baseRects=[...svg.querySelectorAll('rect')].filter(r=>+r.getAttribute('width')<=300&&+r.getAttribute('height')<=90&&+r.getAttribute('height')>=30);
 const overlay=node('g',{class:'v3-original-overlay'});svg.append(overlay);(function(s){const vb=s.getAttribute('viewBox').trim().split(/[\s,]+/).map(Number),bg=[...s.children].find(n=>n.localName==='rect'&&n.getAttribute('fill')==='#ffffff'&&(+n.getAttribute('x')||0)===0&&(+n.getAttribute('y')||0)===0);if(bg){bg.setAttribute('y',String(vb[1]));bg.setAttribute('width',String(vb[2]));bg.setAttribute('height',String(vb[3]));}if(!s.querySelector('[data-mlsys-focus]')){const fg=document.createElementNS('http://www.w3.org/2000/svg','path');fg.setAttribute('d',`M${vb[0]+vb[2]*0.08},${vb[1]+vb[3]*0.08}h${vb[2]*0.84}v${vb[3]*0.84}h${-vb[2]*0.84}z`);fg.setAttribute('fill','none');fg.setAttribute('stroke','none');fg.setAttribute('data-mlsys-focus','');s.insertBefore(fg,s.lastElementChild||null);}})(svg);
 const markerLayer=node('g');overlay.append(markerLayer);
 const packetGroup=node('g',{transform:'translate(10,10)'});overlay.append(packetGroup);
 const packet=node('g',{class:'v3-original-packet',visibility:'hidden'});packet.append(node('rect',{x:-24,y:-10,width:48,height:20,rx:3}),node('text',{'text-anchor':'middle',y:4}));packetGroup.append(packet);
 const canvas=document.createElement('div');canvas.className='v3-original-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original diagram. Swipe horizontally or vertically to inspect; the view follows the active object.');canvas.append(svg);
 const cue=document.createElement('p');cue.className='v3-original-cue';cue.textContent='Swipe the original diagram to inspect. The view follows the active object; Expand keeps the same state.';
 const readout=document.createElement('div');readout.className='v3-original-readout';readout.setAttribute('aria-label','Current systems state');
 const values=spec.fields.map(label=>{const row=document.createElement('div'),name=document.createElement('span'),value=document.createElement('strong');name.textContent=label;row.append(name,value);readout.append(row);return value;});
 let variant=spec.variants?.[0].id||'',player,active=[vb.width/2,vb.height/2];
 const frames=()=>spec.variants?spec.variants.find(v=>v.id===variant).states:spec.states;
 const steps=frames().map(s=>({label:s.label,description:s.description}));
 let choice;
 if(spec.variants){choice=document.createElement('label');choice.className='v3-original-choice';choice.textContent=spec.variantLabel+' ';const select=document.createElement('select');select.setAttribute('aria-label',spec.variantLabel);spec.variants.forEach(v=>{const o=document.createElement('option');o.value=v.id;o.textContent=v.label;select.append(o);});select.addEventListener('change',()=>{variant=select.value;frames().forEach((s,i)=>Object.assign(steps[i],{label:s.label,description:s.description}));player.go(0);});choice.append(select);}
 function follow(x,y){active=[x,y];const scale=svg.getBoundingClientRect().width/vb.width;if(canvas.scrollWidth>canvas.clientWidth)canvas.scrollLeft=Math.max(0,x*scale-canvas.clientWidth/2);if(canvas.scrollHeight>canvas.clientHeight)canvas.scrollTop=Math.max(0,y*scale-canvas.clientHeight/2);}
 function render(i,{stage,details}){
  if(!canvas.isConnected){stage.append(canvas);details.append(cue,readout);}
  const frame=frames()[i];updateGraph(i);packet.setAttribute('visibility','hidden');markerLayer.replaceChildren();
  const prevText=i>0?Object.assign({},spec.defaults,frames()[i-1].text):null,currText=Object.assign({},spec.defaults,frame.text),drawnRects=new Set();
  const frameBox=(px,py,color='#0284c7')=>{const hits=baseRects.filter(r=>{const x=+r.getAttribute('x'),y=+r.getAttribute('y'),w=+r.getAttribute('width'),h=+r.getAttribute('height');return px>=x-6&&px<=x+w+6&&py>=y-6&&py<=y+h+6;}).sort((a,b)=>(+a.getAttribute('width')*+a.getAttribute('height'))-(+b.getAttribute('width')*+b.getAttribute('height')));if(hits[0]&&!drawnRects.has(hits[0])){drawnRects.add(hits[0]);const tr=hits[0].closest('g[transform]')?.getAttribute('transform');markerLayer.append(node('rect',Object.assign({x:hits[0].getAttribute('x'),y:hits[0].getAttribute('y'),width:hits[0].getAttribute('width'),height:hits[0].getAttribute('height'),rx:hits[0].getAttribute('rx')||4,fill:'none',stroke:color,'stroke-width':2.5},tr?{transform:tr}:{})));return true;}return false;};
  for(const [key,b]of Object.entries(bindings)){b.node.innerHTML=b.original;if(b.font)b.node.setAttribute('font-size',b.font);if(b.fill)b.node.setAttribute('fill',b.fill);else b.node.removeAttribute('fill');if(b.weight)b.node.setAttribute('font-weight',b.weight);else b.node.removeAttribute('font-weight');b.node.removeAttribute('opacity');const value=currText[key];if(value!==undefined)b.node.textContent=value;if(spec.slots[key].font)b.node.setAttribute('font-size',spec.slots[key].font);b.node.removeAttribute('textLength');if(spec.slots[key].width&&b.node.getComputedTextLength()>spec.slots[key].width)b.node.setAttribute('textLength',spec.slots[key].width);b.node.setAttribute('lengthAdjust','spacingAndGlyphs');if(prevText&&currText[key]!==prevText[key]){b.node.setAttribute('fill','#0369a1');b.node.setAttribute('font-weight','700');frameBox(spec.slots[key].x,spec.slots[key].y,'#0284c7');}}
  for(const c of circles)for(const k of ['fill','stroke','stroke-width']){if(c[k]!==null)c.n.setAttribute(k,c[k]);}
  for(const p of frame.circles||[]){const c=circles.find(c=>Number(c.n.getAttribute('cx'))===p.x&&Number(c.n.getAttribute('cy'))===p.y&&Number(c.n.getAttribute('r'))===(p.r||8));if(!c)throw Error('Original graph node changed');for(const k of ['fill','stroke','stroke-width'])if(p[k])c.n.setAttribute(k,p[k]);}
  for(const m of frame.marks||[]){frameBox(m.x,m.y,m.color||'#0284c7');}
  if(i>0&&drawnRects.size===0&&frame.motion){const end=frame.motion.route.at(-1);frameBox(end[0],end[1],'#0284c7');}
  values.forEach((v,j)=>v.textContent=frame.values[j]);root.dataset.originalStep=String(i);root.dataset.originalFacts=JSON.stringify(frame.facts);root.dataset.originalVariant=variant;
  follow(...frame.camera);
  if(!details.querySelector('.v3-original-guard')){const p=document.createElement('p');p.className='v3-original-guard';p.textContent=spec.guard;details.append(p);}
 }
 function transition({from,to,onFrame,animate}){
  if(to!==from+1)return;const frame=frames()[to],motion=frame.motion;
  if(!motion){for(const key of frame.fade||[]){const n=bindings[key]?.node;if(n)animate(n,[{opacity:1},{opacity:.15}],{});}return;}
  const route=motion.route,lengths=route.slice(1).map((p,i)=>Math.hypot(p[0]-route[i][0],p[1]-route[i][1])),total=lengths.reduce((a,b)=>a+b,0);
  const width=Math.max(28,Math.min(112,motion.label.length*6+12));packet.querySelector('rect').setAttribute('x',-width/2);packet.querySelector('rect').setAttribute('width',width);packet.querySelector('text').textContent=motion.label;packet.dataset.role=motion.role||'state';packet.setAttribute('visibility','visible');
  onFrame(p=>{let d=total*p,j=0;while(j<lengths.length-1&&d>lengths[j]){d-=lengths[j];j++;}const t=lengths[j]?d/lengths[j]:0,a=route[j],b=route[j+1],x=a[0]+(b[0]-a[0])*t,y=a[1]+(b[1]-a[1])*t;packet.setAttribute('transform',`translate(${x} ${y})`);follow(...(motion.lock_camera?frame.camera:[x,y]));if(p>=1)packet.setAttribute('visibility','hidden');});
 }
 player=window.MLSysOriginalPlayer.create({root,outer:context.outer,title:spec.question,intro:spec.intro,layout:'compact',viewControls:choice,scope:spec.scope,steps,render,transition});
 const resize=new ResizeObserver(()=>follow(...active));resize.observe(canvas);const destroy=player.destroy;player.destroy=()=>{resize.disconnect();destroy();};return player;
};
})();
