# Architecture documentation (C4 model)

| Level | Diagram | Source |
|---|---|---|
| 1 — System context | ![context](c4-context.png) | `c4-context.mmd` |
| 2 — Containers | ![container](c4-container.png) | `c4-container.mmd` |
| 3 — Components (Inference API) | ![component](c4-component.png) | `c4-component.mmd` |

Re-render after editing (Mermaid CLI):
```
npx -p @mermaid-js/mermaid-cli mmdc -i c4-container.mmd -o c4-container.png -s 2 -b white
```

Design decisions: [`../adr/`](../adr/). API endpoints and security controls: [`../api_inventory.md`](../api_inventory.md).
