/* Original chapter artwork with inspectable, endpoint-driven systems state. */
(() => {
'use strict';
const spec = {
  "viewBox": "0 0 720 362",
  "asset": "streaming_token_cancellation.svg",
  "question": "What does local rejection stop, and what requires provider cooperation?",
  "scope": "Two separate outcomes on the original stream/parser/cancellation diagram. The source example rejects token 96 under a 4,096-token allowance. Up to 4,000 later steps can be avoided only when cancellation is honored. Partial proposals never reach a tool.",
  "purpose": "Separate immediate local refusal from conditional provider stop and later KV release.",
  "guard": "A cancel request is not proof of cancellation. Remote KV may be reclaimed only when its consumers have stopped. No latency or realized saving is inferred from token allowance. The two cases are alternatives, not successive outcomes for one request.",
  "slots": {
    "service": {
      "x": 20,
      "y": 74,
      "width": 125,
      "font": 11
    },
    "budget": {
      "x": 20,
      "y": 90,
      "width": 125,
      "font": 10
    },
    "skipped": {
      "x": 426,
      "y": 67,
      "width": 235,
      "font": 12
    },
    "parser0": {
      "x": 185,
      "y": 218,
      "width": 80,
      "font": 11
    },
    "parser1": {
      "x": 260,
      "y": 218,
      "width": 80,
      "font": 11
    },
    "parser2": {
      "x": 410,
      "y": 218,
      "width": 100,
      "font": 11
    },
    "p0": {
      "x": 185,
      "y": 236,
      "width": 75,
      "font": 10
    },
    "p1": {
      "x": 260,
      "y": 236,
      "width": 75,
      "font": 10
    },
    "p2": {
      "x": 410,
      "y": 236,
      "width": 110,
      "font": 10
    },
    "cancel": {
      "x": 600,
      "y": 152,
      "width": 120,
      "font": 12
    },
    "cancel2": {
      "x": 600,
      "y": 168,
      "width": 120,
      "font": 11
    },
    "local1": {
      "x": 150,
      "y": 298,
      "width": 260,
      "font": 12
    },
    "local2": {
      "x": 150,
      "y": 318,
      "width": 260,
      "font": 12
    },
    "local3": {
      "x": 150,
      "y": 338,
      "width": 260,
      "font": 12
    },
    "providerHeading": {"x": 500, "y": 268, "width": 205, "font": 13},
    "remote1": {
      "x": 500,
      "y": 298,
      "width": 205,
      "font": 11
    },
    "remote2": {
      "x": 500,
      "y": 318,
      "width": 205,
      "font": 11
    },
    "remote3": {
      "x": 500,
      "y": 338,
      "width": 205,
      "font": 11
    }
  },
  "defaults": {},
  "fields": [
    "Local proposal",
    "Cancellation request",
    "Provider confirmation",
    "Remote decoding",
    "KV ownership"
  ],
  "variants": [
    {
      "id": "honored",
      "label": "Cancellation honored",
      "states": [
        {
          "label": "Receive a quarantined stream",
          "description": "The runtime opens a quarantined stream buffer under a 4,096-token output allowance; parser state starts at q0 while provider decoding and KV allocation remain active.",
          "text": {
            "service": "decode active",
            "budget": "allowance: 4,096 tokens",
            "skipped": "Conditional saving: not established",
            "parser0": "q0: waiting",
            "parser1": "waiting",
            "parser2": "waiting",
            "p0": "not received",
            "p1": "not received",
            "p2": "not received",
            "cancel": "not sent",
            "cancel2": "no request",
            "local1": "partial proposal never dispatched",
            "local2": "validation pending",
            "local3": "no tool admission",
            "remote1": "decode still active",
            "remote2": "batch departure not established",
            "remote3": "KV held until consumers stop"
          },
          "values": [
            "Quarantined; never dispatched",
            "Not sent",
            "Unconfirmed",
            "May remain active",
            "Held"
          ],
          "facts": {
            "rejected": false,
            "dispatched": false,
            "cancel_sent": false,
            "honored": false,
            "remote_stopped": false,
            "kv_released": false,
            "kv_held": true
          },
          "camera": [
            0,
            210
          ]
        },
        {
          "label": "Hold the opening brace",
          "description": "Token 1 ('{') advances the local stream validator from q0 to q1, and the fragment remains held in quarantine because parsing is not authorization.",
          "text": {
            "service": "decode active",
            "budget": "allowance: 4,096 tokens",
            "skipped": "Conditional saving: not established",
            "parser0": "q0 → q1",
            "parser1": "waiting",
            "parser2": "waiting",
            "p0": "held",
            "p1": "not received",
            "p2": "not received",
            "cancel": "not sent",
            "cancel2": "no request",
            "local1": "partial proposal never dispatched",
            "local2": "validation pending",
            "local3": "no tool admission",
            "remote1": "decode still active",
            "remote2": "batch departure not established",
            "remote3": "KV held until consumers stop"
          },
          "values": [
            "Quarantined; never dispatched",
            "Not sent",
            "Unconfirmed",
            "May remain active",
            "Held"
          ],
          "facts": {
            "rejected": false,
            "dispatched": false,
            "cancel_sent": false,
            "honored": false,
            "remote_stopped": false,
            "kv_released": false,
            "kv_held": true
          },
          "camera": [
            185,
            210
          ],
          "motion": {
            "label": "{",
            "route": [
              [
                185,
                143
              ],
              [
                185,
                218
              ]
            ],
            "role": "memory",
            "lock_camera": false
          }
        },
        {
          "label": "Hold a permitted key",
          "description": "Token 2 ('\"query\"') is permitted by the schema and advances the parser from q1 to q2, and tokens 3 through 95 are also held, because nothing is dispatched before a complete object is validated.",
          "text": {
            "service": "decode active",
            "budget": "allowance: 4,096 tokens",
            "skipped": "Conditional saving: not established",
            "parser0": "q0 → q1",
            "parser1": "q1 → q2",
            "parser2": "waiting",
            "p0": "held",
            "p1": "held",
            "p2": "not received",
            "cancel": "not sent",
            "cancel2": "no request",
            "local1": "partial proposal never dispatched",
            "local2": "validation pending",
            "local3": "no tool admission",
            "remote1": "decode still active",
            "remote2": "batch departure not established",
            "remote3": "KV held until consumers stop"
          },
          "values": [
            "Quarantined; never dispatched",
            "Not sent",
            "Unconfirmed",
            "May remain active",
            "Held"
          ],
          "facts": {
            "rejected": false,
            "dispatched": false,
            "cancel_sent": false,
            "honored": false,
            "remote_stopped": false,
            "kv_released": false,
            "kv_held": true
          },
          "camera": [
            260,
            210
          ],
          "motion": {
            "label": "query",
            "route": [
              [
                260,
                143
              ],
              [
                260,
                218
              ]
            ],
            "role": "memory",
            "lock_camera": false
          }
        },
        {
          "label": "Reject the forbidden key locally",
          "description": "At token 96, the key \"force\" violates the allowed schema. The runtime sets the status to REJECTED, discards the partial proposal, and blocks tool dispatch regardless of provider cooperation.",
          "text": {
            "service": "decode active",
            "budget": "allowance: 4,096 tokens",
            "skipped": "Conditional saving: not established",
            "parser0": "q0 → q1",
            "parser1": "q1 → q2",
            "parser2": "REJECTED",
            "p0": "held",
            "p1": "held",
            "p2": "key not in schema",
            "cancel": "not sent",
            "cancel2": "no request",
            "local1": "partial proposal never dispatched",
            "local2": "rejection recorded",
            "local3": "error returned to the model next turn",
            "remote1": "decode still active",
            "remote2": "batch departure not established",
            "remote3": "KV held until consumers stop"
          },
          "values": [
            "Rejected; never dispatched",
            "Not sent",
            "Unconfirmed",
            "May remain active",
            "Held"
          ],
          "facts": {
            "rejected": true,
            "dispatched": false,
            "cancel_sent": false,
            "honored": false,
            "remote_stopped": false,
            "kv_released": false,
            "kv_held": true
          },
          "camera": [
            410,
            210
          ],
          "motion": {
            "label": "force",
            "route": [
              [
                410,
                143
              ],
              [
                410,
                218
              ]
            ],
            "role": "fault",
            "lock_camera": false
          }
        },
        {
          "label": "Send cancellation upstream",
          "description": "The runtime sends a cancel request. At most 4,000 decode steps can be skipped (4,096 - 96), and fewer if decoding continues while the request is in transit.",
          "text": {
            "service": "stop unconfirmed",
            "budget": "allowance: 4,096 tokens",
            "skipped": "Conditional saving: not established",
            "parser0": "q0 → q1",
            "parser1": "q1 → q2",
            "parser2": "REJECTED",
            "p0": "held",
            "p1": "held",
            "p2": "key not in schema",
            "cancel": "cancel sent",
            "cancel2": "request in flight",
            "local1": "partial proposal never dispatched",
            "local2": "rejection recorded",
            "local3": "error returned to the model next turn",
            "remote1": "decode may continue",
            "remote2": "batch departure not established",
            "remote3": "KV held until consumers stop"
          },
          "values": [
            "Rejected; never dispatched",
            "Sent",
            "Unconfirmed",
            "May remain active",
            "Release unconfirmed"
          ],
          "facts": {
            "rejected": true,
            "dispatched": false,
            "cancel_sent": true,
            "honored": null,
            "remote_stopped": null,
            "kv_released": null,
            "kv_held": null
          },
          "camera": [
            565,
            220
          ],
          "motion": {
            "label": "cancel",
            "route": [
              [
                470,
                222
              ],
              [
                590,
                222
              ],
              [
                590,
                82
              ]
            ],
            "role": "fault",
            "lock_camera": false
          }
        },
        {
          "label": "Remote stop remains unconfirmed",
          "description": "The proposal is already rejected. Sending the cancel request does not show that the service has stopped decoding or released any resources.",
          "text": {
            "service": "stop unconfirmed",
            "budget": "allowance: 4,096 tokens",
            "skipped": "Conditional saving: not established",
            "parser0": "q0 → q1",
            "parser1": "q1 → q2",
            "parser2": "REJECTED",
            "p0": "held",
            "p1": "held",
            "p2": "key not in schema",
            "cancel": "cancel sent",
            "cancel2": "unconfirmed",
            "local1": "partial proposal never dispatched",
            "local2": "rejection recorded",
            "local3": "error returned to the model next turn",
            "remote1": "decode may continue",
            "remote2": "batch departure not established",
            "remote3": "KV held until consumers stop"
          },
          "values": [
            "Rejected; never dispatched",
            "Sent",
            "Unconfirmed",
            "May remain active",
            "Release unconfirmed"
          ],
          "facts": {
            "rejected": true,
            "dispatched": false,
            "cancel_sent": true,
            "honored": null,
            "remote_stopped": null,
            "kv_released": null,
            "kv_held": null
          },
          "camera": [
            565,
            220
          ],
          "marks": [
            {
              "x": 560,
              "y": 158,
              "r": 22,
              "color": "#d97706"
            }
          ]
        },
        {
          "label": "Observe the provider outcome",
          "description": "The provider honors the cancel request when it arrives. Decoding stops, and the request leaves the continuous batch. The provider can skip up to 4,000 decode steps.",
          "text": {
            "service": "decode stopped",
            "budget": "allowance: 4,096 tokens",
            "skipped": "Up to 4,000 decode steps not run",
            "parser0": "q0 → q1",
            "parser1": "q1 → q2",
            "parser2": "REJECTED",
            "p0": "held",
            "p1": "held",
            "p2": "key not in schema",
            "cancel": "cancel sent",
            "cancel2": "honored",
            "local1": "partial proposal never dispatched",
            "local2": "rejection recorded",
            "local3": "error returned to the model next turn",
            "remote1": "decoding stops when cancel arrives",
            "remote2": "request leaves batch",
            "remote3": "KV held until consumers stop"
          },
          "values": [
            "Rejected; never dispatched",
            "Sent",
            "Honored",
            "Stopped",
            "Held"
          ],
          "facts": {
            "rejected": true,
            "dispatched": false,
            "cancel_sent": true,
            "honored": true,
            "remote_stopped": true,
            "kv_released": false,
            "kv_held": true
          },
          "camera": [
            600,
            300
          ],
          "marks": [
            {
              "x": 560,
              "y": 300,
              "r": 22,
              "color": "#0284c7"
            }
          ],
          "motion": {
            "label": "stopped",
            "route": [
              [
                590,
                82
              ],
              [
                650,
                82
              ],
              [
                650,
                298
              ],
              [
                500,
                298
              ]
            ],
            "role": "memory",
            "lock_camera": false
          }
        },
        {
          "label": "Resolve remote resource ownership",
          "description": "The provider releases the request's KV cache blocks only after decoding stops and all device consumers finish using the blocks. Local rejection alone blocks tool dispatch. Had the service ignored the request, it could have decoded and billed up to 4,096 tokens.",
          "text": {
            "service": "decode stopped",
            "budget": "allowance: 4,096 tokens",
            "skipped": "Up to 4,000 decode steps not run",
            "parser0": "q0 → q1",
            "parser1": "q1 → q2",
            "parser2": "REJECTED",
            "p0": "held",
            "p1": "held",
            "p2": "key not in schema",
            "cancel": "cancel sent",
            "cancel2": "honored",
            "local1": "partial proposal never dispatched",
            "local2": "rejection recorded",
            "local3": "error returned to the model next turn",
            "remote1": "decoding stops when cancel arrives",
            "remote2": "request leaves batch",
            "remote3": "KV blocks released"
          },
          "values": [
            "Rejected; never dispatched",
            "Sent",
            "Honored",
            "Stopped",
            "Released after stop"
          ],
          "facts": {
            "rejected": true,
            "dispatched": false,
            "cancel_sent": true,
            "honored": true,
            "remote_stopped": true,
            "kv_released": true,
            "kv_held": false
          },
          "camera": [
            600,
            300
          ],
          "marks": [
            {
              "x": 560,
              "y": 336,
              "r": 22,
              "color": "#16a34a"
            }
          ],
          "motion": {
            "label": "release",
            "route": [
              [
                500,
                298
              ],
              [
                500,
                338
              ]
            ],
            "role": "memory",
            "lock_camera": false
          }
        }
      ]
    },
    {
      "id": "not-honored",
      "label": "Cancellation not honored",
      "states": [
        {
          "label": "Receive a quarantined stream",
          "description": "The runtime quarantines partial JSON under a 4,096-token output allowance, and the parser state starts at q0 because no token has arrived. Provider decoding and KV allocation remain active, and no fragment is eligible for tool dispatch.",
          "text": {
            "service": "decode active",
            "budget": "allowance: 4,096 tokens",
            "skipped": "Conditional saving: not established",
            "parser0": "q0: waiting",
            "parser1": "waiting",
            "parser2": "waiting",
            "p0": "not received",
            "p1": "not received",
            "p2": "not received",
            "cancel": "not sent",
            "cancel2": "no request",
            "local1": "partial proposal never dispatched",
            "local2": "validation pending",
            "local3": "no tool admission",
            "remote1": "decode still active",
            "remote2": "batch departure not established",
            "remote3": "KV held until consumers stop"
          },
          "values": [
            "Quarantined; never dispatched",
            "Not sent",
            "Unconfirmed",
            "May remain active",
            "Held"
          ],
          "facts": {
            "rejected": false,
            "dispatched": false,
            "cancel_sent": false,
            "honored": false,
            "remote_stopped": false,
            "kv_released": false,
            "kv_held": true
          },
          "camera": [
            0,
            210
          ]
        },
        {
          "label": "Hold the opening brace",
          "description": "Streaming token { arrives at the first incremental parser box and advances state q0 → q1 (held). Local parsing is not execution authorization, so the partial proposal stays quarantined.",
          "text": {
            "service": "decode active",
            "budget": "allowance: 4,096 tokens",
            "skipped": "Conditional saving: not established",
            "parser0": "q0 → q1",
            "parser1": "waiting",
            "parser2": "waiting",
            "p0": "held",
            "p1": "not received",
            "p2": "not received",
            "cancel": "not sent",
            "cancel2": "no request",
            "local1": "partial proposal never dispatched",
            "local2": "validation pending",
            "local3": "no tool admission",
            "remote1": "decode still active",
            "remote2": "batch departure not established",
            "remote3": "KV held until consumers stop"
          },
          "values": [
            "Quarantined; never dispatched",
            "Not sent",
            "Unconfirmed",
            "May remain active",
            "Held"
          ],
          "facts": {
            "rejected": false,
            "dispatched": false,
            "cancel_sent": false,
            "honored": false,
            "remote_stopped": false,
            "kv_released": false,
            "kv_held": true
          },
          "camera": [
            185,
            210
          ],
          "motion": {
            "label": "{",
            "route": [
              [
                185,
                143
              ],
              [
                185,
                218
              ]
            ],
            "role": "memory",
            "lock_camera": false
          }
        },
        {
          "label": "Hold a permitted key",
          "description": "The permitted schema key \"query\" arrives at the second parser box and advances state q1 → q2 (held). Because the JSON object is still incomplete and unvalidated, the runtime keeps the proposal quarantined.",
          "text": {
            "service": "decode active",
            "budget": "allowance: 4,096 tokens",
            "skipped": "Conditional saving: not established",
            "parser0": "q0 → q1",
            "parser1": "q1 → q2",
            "parser2": "waiting",
            "p0": "held",
            "p1": "held",
            "p2": "not received",
            "cancel": "not sent",
            "cancel2": "no request",
            "local1": "partial proposal never dispatched",
            "local2": "validation pending",
            "local3": "no tool admission",
            "remote1": "decode still active",
            "remote2": "batch departure not established",
            "remote3": "KV held until consumers stop"
          },
          "values": [
            "Quarantined; never dispatched",
            "Not sent",
            "Unconfirmed",
            "May remain active",
            "Held"
          ],
          "facts": {
            "rejected": false,
            "dispatched": false,
            "cancel_sent": false,
            "honored": false,
            "remote_stopped": false,
            "kv_released": false,
            "kv_held": true
          },
          "camera": [
            260,
            210
          ],
          "motion": {
            "label": "query",
            "route": [
              [
                260,
                143
              ],
              [
                260,
                218
              ]
            ],
            "role": "memory",
            "lock_camera": false
          }
        },
        {
          "label": "Reject the forbidden key locally",
          "description": "At token 96, the key \"force\" violates the allowed schema. The runtime sets the status to REJECTED, discards the partial proposal, and blocks tool dispatch regardless of provider cooperation.",
          "text": {
            "service": "decode active",
            "budget": "allowance: 4,096 tokens",
            "skipped": "Conditional saving: not established",
            "parser0": "q0 → q1",
            "parser1": "q1 → q2",
            "parser2": "REJECTED",
            "p0": "held",
            "p1": "held",
            "p2": "key not in schema",
            "cancel": "not sent",
            "cancel2": "no request",
            "local1": "partial proposal never dispatched",
            "local2": "rejection recorded",
            "local3": "error returned to the model next turn",
            "remote1": "decode still active",
            "remote2": "batch departure not established",
            "remote3": "KV held until consumers stop"
          },
          "values": [
            "Rejected; never dispatched",
            "Not sent",
            "Unconfirmed",
            "May remain active",
            "Held"
          ],
          "facts": {
            "rejected": true,
            "dispatched": false,
            "cancel_sent": false,
            "honored": false,
            "remote_stopped": false,
            "kv_released": false,
            "kv_held": true
          },
          "camera": [
            410,
            210
          ],
          "motion": {
            "label": "force",
            "route": [
              [
                410,
                143
              ],
              [
                410,
                218
              ]
            ],
            "role": "fault",
            "lock_camera": false
          }
        },
        {
          "label": "Send cancellation upstream",
          "description": "The runtime sends a cancel request. At most 4,000 decode steps can be skipped (4,096 - 96), and fewer if decoding continues while the request is in transit.",
          "text": {
            "service": "stop unconfirmed",
            "budget": "allowance: 4,096 tokens",
            "skipped": "Conditional saving: not established",
            "parser0": "q0 → q1",
            "parser1": "q1 → q2",
            "parser2": "REJECTED",
            "p0": "held",
            "p1": "held",
            "p2": "key not in schema",
            "cancel": "cancel sent",
            "cancel2": "request in flight",
            "local1": "partial proposal never dispatched",
            "local2": "rejection recorded",
            "local3": "error returned to the model next turn",
            "remote1": "decode may continue",
            "remote2": "batch departure not established",
            "remote3": "KV held until consumers stop"
          },
          "values": [
            "Rejected; never dispatched",
            "Sent",
            "Unconfirmed",
            "May remain active",
            "Release unconfirmed"
          ],
          "facts": {
            "rejected": true,
            "dispatched": false,
            "cancel_sent": true,
            "honored": null,
            "remote_stopped": null,
            "kv_released": null,
            "kv_held": null
          },
          "camera": [
            565,
            220
          ],
          "motion": {
            "label": "cancel",
            "route": [
              [
                470,
                222
              ],
              [
                590,
                222
              ],
              [
                590,
                82
              ]
            ],
            "role": "fault",
            "lock_camera": false
          }
        },
        {
          "label": "Remote stop remains unconfirmed",
          "description": "The proposal is already rejected. Sending the cancel request does not show that the service has stopped decoding or released any resources.",
          "text": {
            "service": "stop unconfirmed",
            "budget": "allowance: 4,096 tokens",
            "skipped": "Conditional saving: not established",
            "parser0": "q0 → q1",
            "parser1": "q1 → q2",
            "parser2": "REJECTED",
            "p0": "held",
            "p1": "held",
            "p2": "key not in schema",
            "cancel": "cancel sent",
            "cancel2": "unconfirmed",
            "local1": "partial proposal never dispatched",
            "local2": "rejection recorded",
            "local3": "error returned to the model next turn",
            "remote1": "decode may continue",
            "remote2": "batch departure not established",
            "remote3": "KV held until consumers stop"
          },
          "values": [
            "Rejected; never dispatched",
            "Sent",
            "Unconfirmed",
            "May remain active",
            "Release unconfirmed"
          ],
          "facts": {
            "rejected": true,
            "dispatched": false,
            "cancel_sent": true,
            "honored": null,
            "remote_stopped": null,
            "kv_released": null,
            "kv_held": null
          },
          "camera": [
            565,
            220
          ],
          "marks": [
            {
              "x": 560,
              "y": 158,
              "r": 22,
              "color": "#d97706"
            }
          ]
        },
        {
          "label": "Observe the provider outcome",
          "description": "The provider does not honor the cancel request. Remote decoding may continue up to the 4,096-token allowance, so local rejection alone does not guarantee any savings.",
          "text": {
            "service": "decode active",
            "budget": "allowance: 4,096 tokens",
            "skipped": "Conditional saving: not established",
            "parser0": "q0 → q1",
            "parser1": "q1 → q2",
            "parser2": "REJECTED",
            "p0": "held",
            "p1": "held",
            "p2": "key not in schema",
            "cancel": "cancel sent",
            "cancel2": "not honored",
            "local1": "partial proposal never dispatched",
            "local2": "rejection recorded",
            "local3": "error returned to the model next turn",
            "remote1": "decode may continue",
            "remote2": "batch departure not established",
            "remote3": "KV held until consumers stop"
          },
          "values": [
            "Rejected; never dispatched",
            "Sent",
            "Not honored",
            "May remain active",
            "Held"
          ],
          "facts": {
            "rejected": true,
            "dispatched": false,
            "cancel_sent": true,
            "honored": false,
            "remote_stopped": false,
            "kv_released": false,
            "kv_held": true
          },
          "camera": [
            600,
            300
          ],
          "marks": [
            {
              "x": 560,
              "y": 300,
              "r": 22,
              "color": "#0284c7"
            }
          ],
          "motion": {
            "label": "unconfirmed",
            "route": [
              [
                590,
                82
              ],
              [
                650,
                82
              ],
              [
                650,
                298
              ],
              [
                500,
                298
              ]
            ],
            "role": "fault",
            "lock_camera": false
          }
        },
        {
          "label": "Resolve remote resource ownership",
          "description": "Because the provider still has active consumers, KV cache ownership remains held; local rejection at step 96 guarantees local tool safety even when remote storage is not released.",
          "text": {
            "service": "decode active",
            "budget": "allowance: 4,096 tokens",
            "skipped": "Conditional saving: not established",
            "parser0": "q0 → q1",
            "parser1": "q1 → q2",
            "parser2": "REJECTED",
            "p0": "held",
            "p1": "held",
            "p2": "key not in schema",
            "cancel": "cancel sent",
            "cancel2": "not honored",
            "local1": "partial proposal never dispatched",
            "local2": "rejection recorded",
            "local3": "error returned to the model next turn",
            "remote1": "decode may continue",
            "remote2": "batch departure not established",
            "remote3": "KV still pinned by active batch"
          },
          "values": [
            "Rejected; never dispatched",
            "Sent",
            "Not honored",
            "May remain active",
            "Held"
          ],
          "facts": {
            "rejected": true,
            "dispatched": false,
            "cancel_sent": true,
            "honored": false,
            "remote_stopped": false,
            "kv_released": false,
            "kv_held": true
          },
          "camera": [
            600,
            300
          ],
          "marks": [
            {
              "x": 560,
              "y": 336,
              "r": 22,
              "color": "#dc2626"
            }
          ],
          "motion": {
            "label": "held",
            "route": [
              [
                500,
                298
              ],
              [
                500,
                338
              ]
            ],
            "role": "fault",
            "lock_camera": false
          }
        }
      ]
    }
  ],
  "variantLabel": "Provider case",
  "name": "original-v3-streaming-cancellation"
};
const NS='http://www.w3.org/2000/svg';
window.MLSysFigureLessons=window.MLSysFigureLessons||{};
window.MLSysFigureLessons[spec.name]=async(root,context)=>{
 if(!context.verifiedArtwork||!window.MLSysOriginalPlayer)throw Error('Verified original artwork and shared player required');
 const svg=context.verifiedArtwork.cloneNode(true),vb=svg.viewBox.baseVal;
 if(svg.getAttribute('viewBox')!==spec.viewBox)throw Error('Unreviewed original diagram geometry');
 root.classList.add(spec.name);svg.setAttribute('role','img');svg.setAttribute('aria-label',spec.question+' Original chapter diagram with synchronized state.');
 const node=(tag,a={},text)=>{const n=document.createElementNS(NS,tag);Object.entries(a).forEach(([k,v])=>n.setAttribute(k,String(v)));if(text!==undefined)n.textContent=text;return n;};
 // Keep the original lane name. Stack status and allowance below it.
 const allowance=svg.querySelector('text[x="20"][y="74"]');
 allowance.setAttribute('y',spec.slots.budget.y);
 allowance.before(node('text',{x:spec.slots.service.x,y:spec.slots.service.y}));
 const textNodes=[...svg.querySelectorAll('text')],bindings={};
 for(const [key,b]of Object.entries(spec.slots)){const matches=textNodes.filter(n=>Number(n.getAttribute('x'))===b.x&&Number(n.getAttribute('y'))===b.y);if(matches.length!==1)throw Error('Original slot changed: '+key);bindings[key]={node:matches[0],original:matches[0].innerHTML,font:matches[0].getAttribute('font-size'),fill:matches[0].getAttribute('fill'),weight:matches[0].getAttribute('font-weight')};}
 const cancelRoute = svg.querySelector('path[d="M470,222 H590 V82"]');
 if (!cancelRoute) throw Error('Original cancel route changed');
 const token96=svg.querySelector('rect[x="360"][y="126"]');
 const validator96=svg.querySelector('rect[x="350"][y="200"]');
 const localRule=svg.querySelector('line[x1="150"][y1="276"]');
 const localLines=[svg.querySelector('text[x="150"][y="268"]'),bindings.local1.node,bindings.local2.node,bindings.local3.node];
 const circles=[...svg.querySelectorAll('circle')].map(n=>({n,fill:n.getAttribute('fill'),stroke:n.getAttribute('stroke'),'stroke-width':n.getAttribute('stroke-width')}));
 const baseRects=[...svg.querySelectorAll('rect')].filter(r=>+r.getAttribute('width')<500&&+r.getAttribute('height')<260);
 const overlay=node('g',{class:'v3-original-overlay'});svg.append(overlay);(function(s){const vb=s.getAttribute('viewBox').trim().split(/[\s,]+/).map(Number),bg=[...s.children].find(n=>n.localName==='rect'&&n.getAttribute('fill')==='#ffffff'&&(+n.getAttribute('x')||0)===0&&(+n.getAttribute('y')||0)===0);if(bg){bg.setAttribute('y',String(vb[1]));bg.setAttribute('width',String(vb[2]));bg.setAttribute('height',String(vb[3]));}if(!s.querySelector('[data-mlsys-focus]')){const fg=document.createElementNS('http://www.w3.org/2000/svg','path');fg.setAttribute('d',`M${vb[0]+vb[2]*0.08},${vb[1]+vb[3]*0.08}h${vb[2]*0.84}v${vb[3]*0.84}h${-vb[2]*0.84}z`);fg.setAttribute('fill','none');fg.setAttribute('stroke','none');fg.setAttribute('data-mlsys-focus','');s.insertBefore(fg,s.lastElementChild||null);}})(svg);
 const markerLayer=node('g');overlay.append(markerLayer);
 const packet=node('g',{class:'v3-original-packet',visibility:'hidden'});packet.append(node('rect',{x:-24,y:-10,width:48,height:20,rx:3}),node('text',{'text-anchor':'middle',y:4}));overlay.append(packet);
 const canvas=document.createElement('div');canvas.className='v3-original-canvas';canvas.tabIndex=0;canvas.setAttribute('aria-label','Original diagram. Swipe horizontally or vertically to inspect; the view follows the active object.');canvas.append(svg);
 const cue=document.createElement('p');cue.className='v3-original-cue';cue.textContent='Swipe the original diagram to inspect. The view follows the active object; Expand keeps the same state.';
 const readout=document.createElement('div');readout.className='v3-original-readout';readout.setAttribute('aria-label','Current systems state');
 const values=spec.fields.map(label=>{const row=document.createElement('div'),name=document.createElement('span'),value=document.createElement('strong');name.textContent=label;row.append(name,value);readout.append(row);return value;});
 let variant=spec.variants?.[0].id||'',player,active=[vb.width/2,vb.height/2];
 const frames=()=>spec.variants?spec.variants.find(v=>v.id===variant).states:spec.states;
 const steps=frames().map(s=>({label:s.label,description:s.description}));
 const phone=matchMedia('(max-width:600px)');
 let settleFrame;
 let choice;
 if(spec.variants){choice=document.createElement('label');choice.className='v3-original-choice';choice.textContent=spec.variantLabel+' ';const select=document.createElement('select');select.setAttribute('aria-label',spec.variantLabel);spec.variants.forEach(v=>{const o=document.createElement('option');o.value=v.id;o.textContent=v.label;select.append(o);});select.addEventListener('change',()=>{variant=select.value;const seq=root.querySelector('.mlsys-original-sequence select');frames().forEach((s,i)=>{Object.assign(steps[i],{label:s.label,description:s.description});if(seq&&seq.options[i])seq.options[i].textContent=(i+1)+' / '+steps.length+' · '+s.label;});player.go(0);});choice.append(select);}
 function follow(x,y,step){
  active=[x,y,step];
  const scale=svg.getBoundingClientRect().width/vb.width;
  if(!scale)return;
  const span=canvas.clientWidth/scale;
  let left=x-span/2;
  if(step!==undefined){
   // Frame the lanes, held tokens, rejection, then the provider. Keep the
   // active result in the same crop as its token or cancellation arrow.
   const narrow=canvas.scrollWidth>canvas.clientWidth;
   if(!narrow||step===0)left=0;
   else if(step<3)left=140;
   else if(step===3)left=Math.max(140,480-span);
   else left=vb.width-span;
   const localX=step===0&&span<380?15:step===3?Math.max(150,left+10):150;
   for(const line of localLines)line.setAttribute('x',localX);
   localRule.setAttribute('x1',localX);
   // Center the label within the visible part of the dashed bar (163..690).
   let savingX=spec.slots.skipped.x;
   if(narrow){
    const start=Math.max(163,left),end=Math.min(690,left+span);
    savingX=end-start>=210?(start+end)/2:Math.max(savingX,end+110);
   }
   bindings.skipped.node.setAttribute('x',savingX);
  }
  canvas.scrollLeft=Math.max(0,left*scale);
  if(canvas.scrollHeight>canvas.clientHeight)canvas.scrollTop=Math.max(0,y*scale-canvas.clientHeight/2);
 }
 function render(i,{stage,details}){
  if(!canvas.isConnected){stage.append(canvas);details.append(cue,readout);}
  const frame=frames()[i];packet.setAttribute('visibility','hidden');markerLayer.replaceChildren();
  cancelRoute.setAttribute('opacity', frame.facts.cancel_sent ? '1' : '0.12');
  const prevText=i>0?Object.assign({providerHeading:"Service outcome"},spec.defaults,frames()[i-1].text):null,currText=Object.assign({providerHeading:"Service outcome"},spec.defaults,frame.text),drawnRects=new Set();
  const frameBox=(px,py,color='#0284c7')=>{const hits=baseRects.filter(r=>{const x=+r.getAttribute('x'),y=+r.getAttribute('y'),w=+r.getAttribute('width'),h=+r.getAttribute('height');return px>=x-6&&px<=x+w+6&&py>=y-6&&py<=y+h+6;}).sort((a,b)=>(+a.getAttribute('width')*+a.getAttribute('height'))-(+b.getAttribute('width')*+b.getAttribute('height')));if(hits[0]&&!drawnRects.has(hits[0])){drawnRects.add(hits[0]);markerLayer.append(node('rect',{x:hits[0].getAttribute('x'),y:hits[0].getAttribute('y'),width:hits[0].getAttribute('width'),height:hits[0].getAttribute('height'),rx:hits[0].getAttribute('rx')||4,fill:'none',stroke:color,'stroke-width':2.5}));return true;}if(!hits[0]&&px>=500){const fbKey=`fb:${py<200?'cancel':py}`;if(!drawnRects.has(fbKey)){drawnRects.add(fbKey);const fb=py<200?{x:588,y:136,width:82,height:38}:{x:494,y:py-14,width:204,height:22};markerLayer.append(node('rect',{...fb,rx:4,fill:'none',stroke:color,'stroke-width':2.5}));return true;}}return false;};
  for(const [key,b]of Object.entries(bindings)){b.node.innerHTML=b.original;if(b.font)b.node.setAttribute('font-size',b.font);if(b.fill)b.node.setAttribute('fill',b.fill);else b.node.removeAttribute('fill');if(b.weight)b.node.setAttribute('font-weight',b.weight);else b.node.removeAttribute('font-weight');b.node.removeAttribute('opacity');const value=currText[key];if(value!==undefined)b.node.textContent=value;if(spec.slots[key].font)b.node.setAttribute('font-size',spec.slots[key].font);b.node.removeAttribute('textLength');if(spec.slots[key].width&&b.node.getComputedTextLength()>spec.slots[key].width)b.node.setAttribute('textLength',spec.slots[key].width);b.node.setAttribute('lengthAdjust','spacingAndGlyphs');if(prevText&&currText[key]!==prevText[key]){b.node.setAttribute('fill','#0369a1');b.node.setAttribute('font-weight','700');frameBox(spec.slots[key].x,spec.slots[key].y,key==='parser2'||key==='p2'?'#dc2626':'#0284c7');}}
  for(const c of circles)for(const k of ['fill','stroke','stroke-width']){if(c[k]!==null)c.n.setAttribute(k,c[k]);}
  for(const p of frame.circles||[]){const c=circles.find(c=>Number(c.n.getAttribute('cx'))===p.x&&Number(c.n.getAttribute('cy'))===p.y&&Number(c.n.getAttribute('r'))===(p.r||8));if(!c)throw Error('Original graph node changed');for(const k of ['fill','stroke','stroke-width'])if(p[k])c.n.setAttribute(k,p[k]);}
  for(const m of frame.marks||[]){frameBox(m.x,m.y,m.color||'#0284c7');}
  if(i>0&&drawnRects.size===0&&frame.motion){const end=frame.motion.route.at(-1);frameBox(end[0],end[1],'#0284c7');}
  values.forEach((v,j)=>v.textContent=frame.values[j]);root.dataset.originalStep=String(i);root.dataset.originalFacts=JSON.stringify(frame.facts);root.dataset.originalVariant=variant;
  const rejected=frame.facts.rejected;
  for(const box of [token96,validator96]){
   box.setAttribute('fill',rejected?'#fee2e2':'#ffffff');
   box.setAttribute('stroke',rejected?'#dc2626':box===token96?'#94a3b8':'#7c3aed');
   box.setAttribute('stroke-width',rejected?1.5:1.2);
   box.nextElementSibling.setAttribute('fill',rejected?'#b91c1c':'#0f172a');
   box.nextElementSibling.nextElementSibling.setAttribute('fill',rejected?'#b91c1c':'#475569');
  }
  const sending=frame.facts.cancel_sent&&!frames()[i-1]?.facts.cancel_sent;
  cancelRoute.setAttribute('stroke-width',sending?3:1.5);
  if(sending){
   for(const key of ['cancel','cancel2']){
    bindings[key].node.setAttribute('fill','#b91c1c');
    bindings[key].node.setAttribute('font-size',spec.slots[key].font+1);
   }
  }
  follow(...frame.camera,i);
  // Recheck the right edge after the controls and narration have laid out,
  // including jumps that skip the transition. Both provider cases end here.
  cancelAnimationFrame(settleFrame);
  if(i===steps.length-1&&phone.matches){
   settleFrame=requestAnimationFrame(()=>{
    settleFrame=requestAnimationFrame(()=>{
     if(phone.matches&&canvas.isConnected)canvas.scrollTo({left:canvas.scrollWidth-canvas.clientWidth,behavior:'instant'});
    });
   });
  }
  if(!details.querySelector('.v3-original-guard')){const p=document.createElement('p');p.className='v3-original-guard';p.textContent=spec.guard;details.append(p);}
 }
 function transition({from,to,onFrame,animate}){
  if(to!==from+1)return;const frame=frames()[to],motion=frame.motion;
  if(!motion){for(const key of frame.fade||[]){const n=bindings[key]?.node;if(n)animate(n,[{opacity:1},{opacity:.15}],{});}return;}
  const route=motion.route,lengths=route.slice(1).map((p,i)=>Math.hypot(p[0]-route[i][0],p[1]-route[i][1])),total=lengths.reduce((a,b)=>a+b,0);
  const width=Math.max(28,Math.min(112,motion.label.length*6+12));packet.querySelector('rect').setAttribute('x',-width/2);packet.querySelector('rect').setAttribute('width',width);packet.querySelector('text').textContent=motion.label;packet.dataset.role=motion.role||'state';packet.setAttribute('visibility','visible');
  onFrame(p=>{let d=total*p,j=0;while(j<lengths.length-1&&d>lengths[j]){d-=lengths[j];j++;}const t=lengths[j]?d/lengths[j]:0,a=route[j],b=route[j+1],x=a[0]+(b[0]-a[0])*t,y=a[1]+(b[1]-a[1])*t;packet.setAttribute('transform',`translate(${x} ${y})`);follow(...(motion.lock_camera?frame.camera:[x,y]));if(p>=1)packet.setAttribute('visibility','hidden');});
 }
 player=window.MLSysOriginalPlayer.create({root,outer:context.outer,layout:'compact',title:spec.question,intro:'Trace streamed token validation and provider cancellation to see how rejecting a proposal blocks tool dispatch before remaining decode steps run.',scope:spec.scope,viewControls:choice,steps,render,transition});
 // Protect the drawing text when the jump badge is the only visible control.
 function protectText(){
  for(const line of textNodes)line.toggleAttribute('data-mlsys-keep',phone.matches);
 }
 protectText();
 phone.addEventListener('change',protectText);
 const dockObserver=new IntersectionObserver(entries=>{
  root.toggleAttribute('data-controls-visible',entries.at(-1).isIntersecting);
 });
 dockObserver.observe(root.querySelector('.mlsys-original-dock'));
 const resize=new ResizeObserver(()=>follow(...active));resize.observe(canvas);
 const destroy=player.destroy;
 player.destroy=()=>{
  cancelAnimationFrame(settleFrame);
  dockObserver.disconnect();
  phone.removeEventListener('change',protectText);
  resize.disconnect();
  destroy();
 };
 return player;
};
})();
