/* Original chapter artwork with inspectable, endpoint-driven systems state. */
(() => {
'use strict';
const spec = {
  "viewBox": "0 0 720 400",
  "asset": "retrieval_access_control_prefilter.svg",
  "question": "Why can eligible neighbors stay unreachable after access filtering?",
  "scope": "Filtered proximity-graph retrieval under an access-control mask (panel A, 3 left-side and 3 right-side eligible nodes separated by the scope mask) compared against all 3 responses in panel B: partitioning separate sub-indexes by scope (scope X vs. scope Y), seeding an extra eligible entry point, or running an exact scan over the 5 displayed eligible nodes.",
  "purpose": "Follow the greedy walk to its local minimum, then compare remedies that keep the same caller permissions.",
  "guard": "Access permission and graph reachability are distinct. Masked links remain unavailable in every state. The right-hand sketches are alternative responses, not the same graph physically transforming. Exact scanning covers its eligible candidate set but does not remove authorization checks or establish a universal performance benefit.",
  "slots": {
    "stall": {
      "x": 104,
      "y": 158,
      "width": 74,
      "font": 10
    },
    "reach": {
      "x": 320,
      "y": 356,
      "width": 270,
      "font": 11
    },
    "extra": {
      "x": 530,
      "y": 194,
      "width": 110,
      "font": 11
    },
    "score": {
      "x": 452,
      "y": 320,
      "width": 90,
      "font": 11
    }
  },
  "defaults": {},
  "fields": [
    "Permission",
    "Masked objects",
    "Original greedy walk",
    "Remedy",
    "Candidate coverage"
  ],
  "variants": [
    {
      "id": "partition",
      "label": "Partition by scope",
      "states": [
        {
          "label": "Preserve the caller's eligible set",
          "description": "In panel A, green nodes are eligible within the caller's scope while dashed gray nodes and edges are masked out. Although 3 eligible nodes sit near query q on the right side of the scope mask, permission alone does not create a traversable graph path from the left entry.",
          "text": {
            "stall": "",
            "reach": "eligible near q, still unreachable",
            "extra": "extra entry",
            "score": "score all"
          },
          "values": [
            "Unchanged caller scope",
            "Never traversed",
            "At entry",
            "Original walk",
            "Near-q eligible nodes disconnected"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "partition by scope",
            "examined_remedy": [],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": false,
            "visited_left": []
          },
          "camera": [
            180,
            205
          ],
          "marks": []
        },
        {
          "label": "Enter the filtered graph",
          "description": "The greedy graph walk starts at the original blue entry on the left and hops to its first eligible green neighbor (1 of 3 left-side eligible nodes examined). Masked nodes and edges remain untraversed.",
          "text": {
            "stall": "walk frontier",
            "reach": "eligible near q, still unreachable",
            "extra": "extra entry",
            "score": "score all"
          },
          "values": [
            "Unchanged caller scope",
            "Never traversed",
            "At first eligible neighbor",
            "Original walk",
            "Near-q eligible nodes disconnected"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "partition by scope",
            "examined_remedy": [],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": false,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            180,
            205
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            }
          ],
          "motion": {
            "label": "walk",
            "route": [
              [
                60,
                110
              ],
              [
                120,
                124
              ]
            ],
            "role": "memory",
            "lock_camera": true
          }
        },
        {
          "label": "Stop at the local minimum",
          "description": "At the circled node, the greedy walk has no eligible hop closer to q. The lower nodes on the left belong to the same connected component, but reaching them would first take the walk farther from q. The mask cuts every path to the eligible nodes on the right.",
          "text": {
            "stall": "stalls here",
            "reach": "eligible near q, still unreachable",
            "extra": "extra entry",
            "score": "score all"
          },
          "values": [
            "Unchanged caller scope",
            "Never traversed",
            "Stalled at local minimum",
            "Original walk",
            "Near-q eligible nodes disconnected"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "partition by scope",
            "examined_remedy": [],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": true,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            180,
            205
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            }
          ],
          "fade": [
            "stall"
          ]
        },
        {
          "label": "Select the caller's scope partition",
          "description": "In panel B (top sketch, Partition by scope), building separate sub-indexes per scope routes the caller directly into the dedicated scope X partition (3 green eligible nodes) while scope Y remains isolated.",
          "text": {
            "stall": "stalls here",
            "reach": "eligible near q, still unreachable",
            "extra": "extra entry",
            "score": "score all"
          },
          "values": [
            "Unchanged caller scope (scope X)",
            "Excluded from scope X index",
            "Stalled at local minimum",
            "Partition by scope",
            "Entering dedicated scope X graph"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "partition by scope",
            "examined_remedy": [
              [
                426,
                128
              ]
            ],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": true,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            535,
            115
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 426,
              "y": 128,
              "color": "#16a34a",
              "r": 11
            }
          ],
          "motion": {
            "label": "scope X",
            "route": [
              [
                406,
                98
              ],
              [
                426,
                128
              ]
            ],
            "role": "memory",
            "lock_camera": true
          }
        },
        {
          "label": "Traverse the unmasked scope X edge",
          "description": "The scope X index contains edges between eligible documents. Following the displayed edge reaches the next candidate without passing through a masked node.",
          "text": {
            "stall": "stalls here",
            "reach": "eligible near q, still unreachable",
            "extra": "extra entry",
            "score": "score all"
          },
          "values": [
            "Unchanged caller scope (scope X)",
            "Excluded from scope X index",
            "Stalled at local minimum",
            "Partition by scope",
            "2 / 3 scope X nodes examined"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "partition by scope",
            "examined_remedy": [
              [
                426,
                128
              ],
              [
                462,
                114
              ]
            ],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": true,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            535,
            115
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 426,
              "y": 128,
              "color": "#16a34a",
              "r": 11
            },
            {
              "x": 462,
              "y": 114,
              "color": "#16a34a",
              "r": 11
            }
          ],
          "motion": {
            "label": "walk",
            "route": [
              [
                426,
                128
              ],
              [
                462,
                114
              ]
            ],
            "role": "memory",
            "lock_camera": true
          }
        },
        {
          "label": "Complete the scope X partition walk",
          "description": "One more hop inside scope X reaches the third of the 3 scope X nodes while the 3 gray scope Y nodes in the adjacent box are never touched.",
          "text": {
            "stall": "stalls here",
            "reach": "eligible near q, still unreachable",
            "extra": "extra entry",
            "score": "score all"
          },
          "values": [
            "Unchanged caller scope (scope X)",
            "Excluded from scope X index",
            "Stalled at local minimum",
            "Partition by scope",
            "All 3 scope X nodes reached"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "partition by scope",
            "examined_remedy": [
              [
                426,
                128
              ],
              [
                462,
                114
              ],
              [
                498,
                130
              ]
            ],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": true,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            535,
            115
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 426,
              "y": 128,
              "color": "#16a34a",
              "r": 11
            },
            {
              "x": 462,
              "y": 114,
              "color": "#16a34a",
              "r": 11
            },
            {
              "x": 498,
              "y": 130,
              "color": "#16a34a",
              "r": 11
            }
          ],
          "motion": {
            "label": "walk",
            "route": [
              [
                462,
                114
              ],
              [
                498,
                130
              ]
            ],
            "role": "memory",
            "lock_camera": true
          }
        },
        {
          "label": "Return candidates without relaxing permission",
          "description": "In this example, partitioning by scope restores graph connectivity within scope X (all 3 scope X nodes reachable) at the storage cost of maintaining per-scope sub-indexes, without relaxing scope Y isolation.",
          "text": {
            "stall": "stalls here",
            "reach": "eligible near q, still unreachable",
            "extra": "extra entry",
            "score": "score all"
          },
          "values": [
            "Unchanged caller scope (scope X)",
            "Never traversed",
            "Stalled at local minimum",
            "Partition by scope",
            "3 / 3 scope X candidates returned"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "partition by scope",
            "examined_remedy": [
              [
                426,
                128
              ],
              [
                462,
                114
              ],
              [
                498,
                130
              ]
            ],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": true,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            535,
            115
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 426,
              "y": 128,
              "color": "#16a34a",
              "r": 11
            },
            {
              "x": 462,
              "y": 114,
              "color": "#16a34a",
              "r": 11
            },
            {
              "x": 498,
              "y": 130,
              "color": "#16a34a",
              "r": 11
            }
          ]
        }
      ]
    },
    {
      "id": "entry",
      "label": "Extra eligible entry point",
      "states": [
        {
          "label": "Preserve the caller's eligible set",
          "description": "In panel A, green nodes are eligible within the caller's scope while dashed gray nodes and edges are masked out. Although 3 eligible nodes sit near query q on the right side of the scope mask, permission alone does not create a traversable graph path from the left entry.",
          "text": {
            "stall": "",
            "reach": "eligible near q, still unreachable",
            "extra": "extra entry",
            "score": "score all"
          },
          "values": [
            "Unchanged caller scope",
            "Never traversed",
            "At entry",
            "Original walk",
            "Near-q eligible nodes disconnected"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "extra entry",
            "examined_remedy": [],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": false,
            "visited_left": []
          },
          "camera": [
            180,
            205
          ],
          "marks": []
        },
        {
          "label": "Enter the filtered graph",
          "description": "The greedy graph walk starts at the original blue entry on the left and hops to its first eligible green neighbor (1 of 3 left-side eligible nodes examined). Masked nodes and edges remain untraversed.",
          "text": {
            "stall": "walk frontier",
            "reach": "eligible near q, still unreachable",
            "extra": "extra entry",
            "score": "score all"
          },
          "values": [
            "Unchanged caller scope",
            "Never traversed",
            "At first eligible neighbor",
            "Original walk",
            "Near-q eligible nodes disconnected"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "extra entry",
            "examined_remedy": [],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": false,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            180,
            205
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            }
          ],
          "motion": {
            "label": "walk",
            "route": [
              [
                60,
                110
              ],
              [
                120,
                124
              ]
            ],
            "role": "memory",
            "lock_camera": true
          }
        },
        {
          "label": "Stop at the local minimum",
          "description": "At the circled node, the greedy walk has no eligible hop closer to q. The lower nodes on the left belong to the same connected component, but reaching them would first take the walk farther from q. The mask cuts every path to the eligible nodes on the right.",
          "text": {
            "stall": "stalls here",
            "reach": "eligible near q, still unreachable",
            "extra": "extra entry",
            "score": "score all"
          },
          "values": [
            "Unchanged caller scope",
            "Never traversed",
            "Stalled at local minimum",
            "Original walk",
            "Near-q eligible nodes disconnected"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "extra entry",
            "examined_remedy": [],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": true,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            180,
            205
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            }
          ],
          "fade": [
            "stall"
          ]
        },
        {
          "label": "Seed the disconnected eligible region",
          "description": "In panel B (middle sketch), seeding 1 extra eligible entry point inside the right-side permitted component reaches the first of the 3 disconnected eligible nodes near query q without passing through a masked node.",
          "text": {
            "stall": "stalls here",
            "reach": "eligible near q, still unreachable",
            "extra": "extra eligible entry",
            "score": "score all"
          },
          "values": [
            "Unchanged caller scope",
            "Never traversed",
            "Stalled at local minimum",
            "Extra eligible entry",
            "Permitted candidates reached"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "extra entry",
            "examined_remedy": [
              [
                556,
                232
              ]
            ],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": true,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            600,
            220
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 556,
              "y": 232,
              "color": "#0284c7",
              "r": 11
            }
          ],
          "motion": {
            "label": "seed",
            "route": [
              [
                530,
                206
              ],
              [
                556,
                232
              ]
            ],
            "role": "memory",
            "lock_camera": true
          }
        },
        {
          "label": "Traverse inside the eligible region",
          "description": "From that seeded node, the walk follows an unmasked edge inside the right-side component to reach the second of the 3 eligible nodes near query q under the same caller scope.",
          "text": {
            "stall": "stalls here",
            "reach": "eligible near q, still unreachable",
            "extra": "extra eligible entry",
            "score": "score all"
          },
          "values": [
            "Unchanged caller scope",
            "Never traversed",
            "Stalled at local minimum",
            "Extra eligible entry",
            "Permitted candidates reached"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "extra entry",
            "examined_remedy": [
              [
                556,
                232
              ],
              [
                598,
                212
              ]
            ],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": true,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            600,
            220
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 556,
              "y": 232,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 598,
              "y": 212,
              "color": "#0284c7",
              "r": 11
            }
          ],
          "motion": {
            "label": "walk",
            "route": [
              [
                556,
                232
              ],
              [
                598,
                212
              ]
            ],
            "role": "memory",
            "lock_camera": true
          }
        },
        {
          "label": "Reach the remaining eligible candidate",
          "description": "From the extra entry point, the traversal can reach all three candidates in this permitted component. The original entry in panel A could reach none of these candidates.",
          "text": {
            "stall": "stalls here",
            "reach": "eligible near q, still unreachable",
            "extra": "extra eligible entry",
            "score": "score all"
          },
          "values": [
            "Unchanged caller scope",
            "Never traversed",
            "Stalled at local minimum",
            "Extra eligible entry",
            "Permitted candidates reached"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "extra entry",
            "examined_remedy": [
              [
                556,
                232
              ],
              [
                598,
                212
              ],
              [
                664,
                226
              ]
            ],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": true,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            600,
            220
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 556,
              "y": 232,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 598,
              "y": 212,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 664,
              "y": 226,
              "color": "#0284c7",
              "r": 11
            }
          ],
          "motion": {
            "label": "walk",
            "route": [
              [
                598,
                212
              ],
              [
                664,
                226
              ]
            ],
            "role": "memory",
            "lock_camera": true
          }
        },
        {
          "label": "Return candidates without relaxing permission",
          "description": "Candidate retrieval finishes using only permitted nodes within the original caller scope. Neither extra entry points nor exact eligible scans grant access to masked objects.",
          "text": {
            "stall": "stalls here",
            "reach": "eligible near q, still unreachable",
            "extra": "3 / 3 eligible returned",
            "score": "score all"
          },
          "values": [
            "Unchanged caller scope",
            "Never traversed",
            "Stalled at local minimum",
            "Extra eligible entry",
            "Permitted candidates reached"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "extra entry",
            "examined_remedy": [
              [
                556,
                232
              ],
              [
                598,
                212
              ],
              [
                664,
                226
              ]
            ],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": true,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            600,
            220
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 556,
              "y": 232,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 598,
              "y": 212,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 664,
              "y": 226,
              "color": "#0284c7",
              "r": 11
            }
          ]
        }
      ]
    },
    {
      "id": "exact",
      "label": "Exact scan of eligible set",
      "states": [
        {
          "label": "Preserve the caller's eligible set",
          "description": "In panel A, green nodes are eligible within the caller's scope while dashed gray nodes and edges are masked out. Although 3 eligible nodes sit near query q on the right side of the scope mask, permission alone does not create a traversable graph path from the left entry.",
          "text": {
            "stall": "",
            "reach": "eligible near q, still unreachable",
            "extra": "extra entry",
            "score": "score all"
          },
          "values": [
            "Unchanged caller scope",
            "Never traversed",
            "At entry",
            "Original walk",
            "Near-q eligible nodes disconnected"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "exact scan",
            "examined_remedy": [],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": false,
            "visited_left": []
          },
          "camera": [
            180,
            205
          ],
          "marks": []
        },
        {
          "label": "Enter the filtered graph",
          "description": "The greedy graph walk starts at the original blue entry on the left and hops to its first eligible green neighbor (1 of 3 left-side eligible nodes examined). Masked nodes and edges remain untraversed.",
          "text": {
            "stall": "walk frontier",
            "reach": "eligible near q, still unreachable",
            "extra": "extra entry",
            "score": "score all"
          },
          "values": [
            "Unchanged caller scope",
            "Never traversed",
            "At first eligible neighbor",
            "Original walk",
            "Near-q eligible nodes disconnected"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "exact scan",
            "examined_remedy": [],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": false,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            180,
            205
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            }
          ],
          "motion": {
            "label": "walk",
            "route": [
              [
                60,
                110
              ],
              [
                120,
                124
              ]
            ],
            "role": "memory",
            "lock_camera": true
          }
        },
        {
          "label": "Stop at the local minimum",
          "description": "At the circled node, the greedy walk has no eligible hop closer to q. The lower nodes on the left belong to the same connected component, but reaching them would first take the walk farther from q. The mask cuts every path to the eligible nodes on the right.",
          "text": {
            "stall": "stalls here",
            "reach": "eligible near q, still unreachable",
            "extra": "extra entry",
            "score": "score all"
          },
          "values": [
            "Unchanged caller scope",
            "Never traversed",
            "Stalled at local minimum",
            "Original walk",
            "Near-q eligible nodes disconnected"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "exact scan",
            "examined_remedy": [],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": true,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            180,
            205
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            }
          ],
          "fade": [
            "stall"
          ]
        },
        {
          "label": "Switch to an exact eligible scan",
          "description": "In panel B (bottom sketch), when the filtered graph is small or heavily fragmented, retrieval switches to an exact scan of the eligible set and scores the first of 5 displayed eligible candidates directly against query q.",
          "text": {
            "stall": "stalls here",
            "reach": "eligible near q, still unreachable",
            "extra": "extra entry",
            "score": "scoring eligible"
          },
          "values": [
            "Unchanged caller scope",
            "Never traversed",
            "Stalled at local minimum",
            "Exact eligible scan",
            "Permitted candidates reached"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "exact scan",
            "examined_remedy": [
              [
                508,
                330
              ]
            ],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": true,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            535,
            330
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 508,
              "y": 330,
              "color": "#0284c7",
              "r": 11
            }
          ],
          "motion": {
            "label": "score",
            "route": [
              [
                410,
                330
              ],
              [
                481,
                330
              ],
              [
                508,
                330
              ]
            ],
            "role": "memory",
            "lock_camera": true
          }
        },
        {
          "label": "Score eligible candidates directly",
          "description": "Direct scoring evaluates 2 more eligible candidates (3 of 5 displayed eligible nodes scored) without relying on graph edges or passing through a masked node.",
          "text": {
            "stall": "stalls here",
            "reach": "eligible near q, still unreachable",
            "extra": "extra entry",
            "score": "scoring eligible"
          },
          "values": [
            "Unchanged caller scope",
            "Never traversed",
            "Stalled at local minimum",
            "Exact eligible scan",
            "Permitted candidates reached"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "exact scan",
            "examined_remedy": [
              [
                508,
                330
              ],
              [
                546,
                330
              ],
              [
                584,
                330
              ]
            ],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": true,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            535,
            330
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 508,
              "y": 330,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 546,
              "y": 330,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 584,
              "y": 330,
              "color": "#0284c7",
              "r": 11
            }
          ],
          "motion": {
            "label": "score",
            "route": [
              [
                508,
                330
              ],
              [
                546,
                330
              ],
              [
                584,
                330
              ]
            ],
            "role": "memory",
            "lock_camera": true
          }
        },
        {
          "label": "Complete eligible scoring",
          "description": "The exact scan finishes scoring all 5 displayed eligible candidates directly against query q, ensuring that zero eligible candidates are missed due to graph disconnection.",
          "text": {
            "stall": "stalls here",
            "reach": "eligible near q, still unreachable",
            "extra": "extra entry",
            "score": "all scored"
          },
          "values": [
            "Unchanged caller scope",
            "Never traversed",
            "Stalled at local minimum",
            "Exact eligible scan",
            "Displayed eligible set scored"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "exact scan",
            "examined_remedy": [
              [
                508,
                330
              ],
              [
                546,
                330
              ],
              [
                584,
                330
              ],
              [
                622,
                330
              ],
              [
                660,
                330
              ]
            ],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": true,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            535,
            330
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 508,
              "y": 330,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 546,
              "y": 330,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 584,
              "y": 330,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 622,
              "y": 330,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 660,
              "y": 330,
              "color": "#0284c7",
              "r": 11
            }
          ],
          "motion": {
            "label": "score",
            "route": [
              [
                584,
                330
              ],
              [
                622,
                330
              ],
              [
                660,
                330
              ]
            ],
            "role": "memory",
            "lock_camera": true
          }
        },
        {
          "label": "Return candidates without relaxing permission",
          "description": "Candidate retrieval finishes using only permitted nodes within the original caller scope. Neither extra entry points nor exact eligible scans grant access to masked objects.",
          "text": {
            "stall": "stalls here",
            "reach": "eligible near q, still unreachable",
            "extra": "extra entry",
            "score": "5 / 5 scored"
          },
          "values": [
            "Unchanged caller scope",
            "Never traversed",
            "Stalled at local minimum",
            "Exact eligible scan",
            "Displayed eligible set scored"
          ],
          "facts": {
            "masked_traversed": false,
            "permission_scope_unchanged": true,
            "remedy": "exact scan",
            "examined_remedy": [
              [
                508,
                330
              ],
              [
                546,
                330
              ],
              [
                584,
                330
              ],
              [
                622,
                330
              ],
              [
                660,
                330
              ]
            ],
            "query_moved": false,
            "similarity_ranking_invented": false,
            "greedy_stalled": true,
            "visited_left": [
              [
                120,
                124
              ]
            ]
          },
          "camera": [
            535,
            330
          ],
          "marks": [
            {
              "x": 120,
              "y": 124,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 508,
              "y": 330,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 546,
              "y": 330,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 584,
              "y": 330,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 622,
              "y": 330,
              "color": "#0284c7",
              "r": 11
            },
            {
              "x": 660,
              "y": 330,
              "color": "#0284c7",
              "r": 11
            }
          ]
        }
      ]
    }
  ],
  "variantLabel": "Retrieval response",
  "minWidth": 760,
  "name": "original-v3-access-prefilter"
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
 for(const [key,b]of Object.entries(spec.slots)){const matches=textNodes.filter(n=>Number(n.getAttribute('x'))===b.x&&Number(n.getAttribute('y'))===b.y);if(matches.length!==1)throw Error('Original slot changed: '+key);bindings[key]={node:matches[0],original:matches[0].innerHTML,font:matches[0].getAttribute('font-size')};}
 const circles=[...svg.querySelectorAll('circle')].map(n=>({n,fill:n.getAttribute('fill'),stroke:n.getAttribute('stroke'),'stroke-width':n.getAttribute('stroke-width')}));
 const stallRing=svg.querySelector('circle[cx="120"][cy="124"][r="14"]');
 const phone=window.matchMedia('(max-width: 600px)');
 const overlay=node('g',{class:'v3-original-overlay'});svg.append(overlay);
 const focus=node('rect',{'data-mlsys-focus':'',fill:'none',stroke:'none'});
 overlay.append(focus);
 // Panel B's row boundaries are the header rule, the two dividers and the bottom border.
 const rows={partition:[46,158],entry:[158,266],exact:[266,380]};
 const markerLayer=node('g');overlay.append(markerLayer);
 const packet=node('g',{class:'v3-original-packet',visibility:'hidden'});packet.append(node('rect',{x:-24,y:-10,width:48,height:20,rx:3}),node('text',{'text-anchor':'middle',y:4}));overlay.append(packet);
 const canvas=document.createElement('div');canvas.className='v3-original-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original diagram. Swipe horizontally or vertically to inspect; the view follows the active object.');canvas.append(svg);
 const cue=document.createElement('p');cue.className='v3-original-cue';cue.textContent='Swipe the original diagram to inspect. The view follows the active object; Expand keeps the same state.';
 const readout=document.createElement('div');readout.className='v3-original-readout';readout.setAttribute('aria-label','Current systems state');
 const values=spec.fields.map(label=>{const row=document.createElement('div'),name=document.createElement('span'),value=document.createElement('strong');name.textContent=label;row.append(name,value);readout.append(row);return value;});
 let variant=spec.variants?.[0].id||'',player,active=[vb.width/2,vb.height/2];
 const frames=()=>spec.variants?spec.variants.find(v=>v.id===variant).states:spec.states;
 const steps=frames().map(s=>({label:s.label,description:s.description}));
 let choice;
 if(spec.variants){choice=document.createElement('label');choice.className='v3-original-choice';choice.textContent=spec.variantLabel+' ';const select=document.createElement('select');select.setAttribute('aria-label',spec.variantLabel);spec.variants.forEach(v=>{const o=document.createElement('option');o.value=v.id;o.textContent=v.label;select.append(o);});select.addEventListener('change',()=>{variant=select.value;const seq=root.querySelector('.mlsys-original-sequence select');frames().forEach((s,i)=>{Object.assign(steps[i],{label:s.label,description:s.description});if(seq&&seq.options[i])seq.options[i].textContent=(i+1)+' / '+steps.length+' · '+s.label;});player.go(0);});choice.append(select);}
 function follow(x,y){
  active=[x,y];
  const response=x>=vb.width/2;
  const [top,bottom]=response?rows[variant]:[20,380];
  const bounds=phone.matches?[response?380:20,top,320,bottom-top]:[vb.width*.08,vb.height*.08,vb.width*.84,vb.height*.84];
  ['x','y','width','height'].forEach((key,i)=>focus.setAttribute(key,bounds[i]));
  // Anchor the scroll origin to the active panel, even when layout resets the scroll offset.
  canvas.classList.toggle('panel-b',phone.matches&&response);
  if(phone.matches){
   canvas.scrollLeft=0;
   return;
  }
  const scale=svg.getBoundingClientRect().width/vb.width;
  if(canvas.scrollWidth>canvas.clientWidth)canvas.scrollLeft=Math.max(0,x*scale-canvas.clientWidth/2);
  if(canvas.scrollHeight>canvas.clientHeight)canvas.scrollTop=Math.max(0,y*scale-canvas.clientHeight/2);
 }
 function render(i,{stage,details}){
  if(!canvas.isConnected){stage.append(canvas);details.append(cue,readout);}
  const frame=frames()[i];packet.setAttribute('visibility','hidden');markerLayer.replaceChildren();
  stallRing.setAttribute('visibility',frame.facts.greedy_stalled?'visible':'hidden');
  for(const [key,b]of Object.entries(bindings)){b.node.innerHTML=b.original;if(b.font)b.node.setAttribute('font-size',b.font);if(key==='stall')b.node.setAttribute('x','106');b.node.removeAttribute('opacity');const value=Object.assign({},spec.defaults,frame.text)[key];if(value!==undefined)b.node.textContent=value;if(spec.slots[key].font)b.node.setAttribute('font-size',spec.slots[key].font);b.node.removeAttribute('textLength');if(spec.slots[key].width&&b.node.getComputedTextLength()>spec.slots[key].width)b.node.setAttribute('textLength',spec.slots[key].width);b.node.setAttribute('lengthAdjust','spacingAndGlyphs');}
  for(const c of circles)for(const k of ['fill','stroke','stroke-width']){if(c[k]!==null)c.n.setAttribute(k,c[k]);}
  for(const p of frame.circles||[]){const c=circles.find(c=>Number(c.n.getAttribute('cx'))===p.x&&Number(c.n.getAttribute('cy'))===p.y&&Number(c.n.getAttribute('r'))===(p.r||8));if(!c)throw Error('Original graph node changed');for(const k of ['fill','stroke','stroke-width'])if(p[k])c.n.setAttribute(k,p[k]);}
  for(const m of frame.marks||[]){markerLayer.append(node('circle',{cx:m.x,cy:m.y,r:m.r||12,fill:'none',stroke:m.color||'#0284c7','stroke-width':2}));}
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
 player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:spec.question,intro:'Follow the greedy walk to the circled local minimum, then compare scope partitioning, an extra entry point, and an exact scan.',scope:spec.scope,viewControls:choice,steps,render,transition});
 const stage=canvas.parentElement,banner=root.querySelector('.mlsys-original-jump-anchor');
 function placeBanner(){
  if(phone.matches)stage.before(banner);
  else stage.after(banner);
  follow(...active);
 }
 if(phone.matches)placeBanner();
 phone.addEventListener('change',placeBanner);
 const resize=new ResizeObserver(()=>follow(...active));resize.observe(canvas);const destroy=player.destroy;player.destroy=()=>{phone.removeEventListener('change',placeBanner);resize.disconnect();destroy();};return player;
};
})();
