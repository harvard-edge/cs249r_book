// Presentation and positioning options for a Boarding.js tour. Each tour owns
// its steps and completion flag, so starting one never dismisses another.
// finish runs when the tour completes, closes or resets.
export function tourOptions(root, className, finish) {
    return {
        root,
        container: root,
        className,
        animate: true,
        animationDuration: 400,
        opacity: 0.8,
        padding: 10,
        allowClose: true,
        keyboardControl: true,
        showButtons: true,
        scrollIntoViewOptions: {behavior: 'smooth', block: 'center'},
        styles: {
            popover: {
                'z-index': '99999',
                position: 'fixed',
                'max-width': '300px',
                'transform-origin': 'center center',
                'max-height': '80vh',
                'overflow-y': 'auto'
            }
        },
        onBeforeHighlighted({node}) {
            if (node) {
                const rect = node.getBoundingClientRect();
                if (rect.top < 0 || rect.left < 0 ||
                    rect.bottom > window.innerHeight || rect.right > window.innerWidth) {
                    node.scrollIntoView({behavior: 'smooth', block: 'center'});
                }
            }
            return new Promise(resolve => setTimeout(resolve, 100));
        },
        onPopoverRender({popoverWrapper}) {
            if (!popoverWrapper) return;
            // Remove popovers left over from earlier steps.
            root.querySelectorAll('.' + className).forEach(previous => {
                if (previous !== popoverWrapper) previous.remove();
            });
            Object.assign(popoverWrapper.style, {
                zIndex: '99999',
                position: 'fixed',
                backgroundColor: 'var(--socratiq-bg, #ffffff)',
                color: 'var(--socratiq-text, #1f2328)',
                padding: '1rem',
                borderRadius: '0.5rem',
                boxShadow: '0 0 10px rgba(0,0,0,0.2)',
                transition: 'opacity 0.3s ease-in-out',
                transformOrigin: 'center center'
            });
            const rect = popoverWrapper.getBoundingClientRect();
            if (rect.right > window.innerWidth) {
                popoverWrapper.style.left = (window.innerWidth - rect.width - 20) + 'px';
            }
            if (rect.bottom > window.innerHeight) {
                popoverWrapper.style.top = (window.innerHeight - rect.height - 20) + 'px';
            }
        },
        onComplete: finish,
        onClose: finish,
        onReset: finish
    };
}
