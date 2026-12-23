// Hover tooltips for buttons in the widget. One shared tooltip element lives in
// document.body, outside the shadow root, and is created on the first hover.
let shadowEl;

// Styles are added once, to the first shadow root that enables a tooltip.
function ensureTooltipStyles(shadowRoot) {
    if (!shadowRoot.querySelector('#tooltip-styles-socratiQ')) {
        const style = document.createElement('style');
        style.id = 'tooltip-styles-socratiQ';
        style.textContent = `
            /* Tooltip styles */
            [data-tooltip-text-socratiQ] {
                position: relative;
                cursor: pointer;
            }
            
            .tooltip-container-socratiQ {
                position: fixed;
                z-index: 100000;
                pointer-events: none;
                opacity: 0;
                transition: opacity 0.2s;
                background-color: #333;
                color: white;
                padding: 4px 8px;
                border-radius: 4px;
                font-size: 12px;
                white-space: nowrap;
            }

            /* Remove focus outline on pointer focus while preserving keyboard :focus-visible */
            button:focus:not(:focus-visible) {
                outline: none !important;
                box-shadow: none !important;
            }

            /* Optional: Add a subtle hover effect instead */
            button:hover {
                opacity: 0.8;
            }
        `;
        shadowRoot.appendChild(style);
    }
}

function createTooltipTemplate(shadowRoot) {
    const tooltip = document.createElement('div');
    tooltip.className = 'tooltip-container-socratiQ';
    tooltip.style.cssText = `
        position: fixed;
        z-index: 100000;
        pointer-events: none;
        opacity: 0;
        transition: opacity 0.2s;
        background-color: #333;
        color: white;
        padding: 4px 8px;
        border-radius: 4px;
        font-size: 12px;
        white-space: nowrap;
        display: none;
    `;
    
    // Appended to document.body so that no container in the widget can clip it.
    document.body.appendChild(tooltip);
    return tooltip;
}

function positionTooltip(tooltip, element) {
    const elementRect = element.getBoundingClientRect();
    const tooltipRect = tooltip.getBoundingClientRect();
    const viewportWidth = window.innerWidth;
    
    // Default position is above the element, centered.
    let top = elementRect.top - 10;
    let left = elementRect.left + (elementRect.width / 2);
    let transform = 'translate(-50%, -100%)';
    
    if (top - tooltipRect.height < 0) {
        top = elementRect.bottom + 10;
        transform = 'translate(-50%, 0)';
    }
    
    if (left + (tooltipRect.width / 2) > viewportWidth) {
        left = viewportWidth - 10;
        transform = `translate(-100%, ${top - tooltipRect.height < 0 ? '0' : '-100%'})`;
    }
    
    if (left - (tooltipRect.width / 2) < 0) {
        left = 10;
        transform = `translate(0, ${top - tooltipRect.height < 0 ? '0' : '-100%'})`;
    }
    
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${top}px`;
    tooltip.style.transform = transform;
}

function handleMouseEnter(event) {
    const element = event.target;
    const tooltipText = element.getAttribute('data-tooltip-text-socratiQ');
    if (!tooltipText) return;

    let tooltip = document.querySelector('.tooltip-container-socratiQ');
    if (!tooltip) {
        tooltip = createTooltipTemplate(shadowEl);
    }

    tooltip.textContent = tooltipText;
    tooltip.style.display = 'block';
    
    requestAnimationFrame(() => {
        positionTooltip(tooltip, element);
        tooltip.style.opacity = '1';
    });
}

// Also handles clicks, which hide the tooltip at once instead of fading it.
function handleMouseLeave(event) {
    const tooltip = document.querySelector('.tooltip-container-socratiQ');
    if (tooltip) {
        tooltip.style.opacity = '0';
        if (event?.type === 'click') {
            tooltip.style.display = 'none';
            return;
        }
        setTimeout(() => {
            tooltip.style.display = 'none';
        }, 200);
    }
}

// Sets or replaces the tooltip text. Safe to call again on the same element.
export function enableTooltip(element, text, shadowRoot) {
    if(!element) {
        return;
    }

    if (!shadowEl) {
        shadowEl = shadowRoot;
        ensureTooltipStyles(shadowRoot);
    }

    element.removeEventListener('mouseenter', handleMouseEnter);
    element.removeEventListener('mouseleave', handleMouseLeave);
    element.removeEventListener('click', handleMouseLeave);
    
    element.setAttribute('data-tooltip-text-socratiQ', text);
    element.addEventListener('mouseenter', handleMouseEnter);
    element.addEventListener('mouseleave', handleMouseLeave);
    element.addEventListener('click', handleMouseLeave);

    element.style.cursor = 'pointer';
}

// Enables tooltips for every element that already has the text attribute.
export function initializeTooltips(shadowRoot) {
    if (!shadowEl) {
        shadowEl = shadowRoot;
        ensureTooltipStyles(shadowRoot);
    }
    
    const tooltipElements = shadowRoot.querySelectorAll('[data-tooltip-text-socratiQ]');
    
    tooltipElements.forEach(element => {
        const text = element.getAttribute('data-tooltip-text-socratiQ');
        enableTooltip(element, text, shadowRoot);
    });
}
