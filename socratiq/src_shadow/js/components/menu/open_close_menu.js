// Opens and closes the Study tools panel, and handles its Ctrl/Cmd + / shortcut.

// Connects the panel's toggle button. Safe to call more than once.
export function initializeMenuSlide(shadowEle) {
  if (!shadowEle) {
    console.error('Shadow element is required');
    return;
  }

  const toggleButton = shadowEle.getElementById('toggleButton');
  if (!toggleButton) {
    console.error('Toggle button not found');
    return;
  }

  // Replacing the button drops any earlier listener.
  const newToggleButton = toggleButton.cloneNode(true);
  toggleButton.parentNode.replaceChild(newToggleButton, toggleButton);

  newToggleButton.addEventListener('click', () => menu_slide(shadowEle));
}

/**
 * Toggle the panel. With the pushContent setting on, it also changes the page's
 * right margin so the panel does not cover the text on wide screens.
 */
export function menu_slide(shadowEle) {
  if (!shadowEle) {
    console.error('Shadow element is required');
    return;
  }

  const menu = shadowEle.getElementById('text-selection-menu');
  const menuToggleCheckbox = shadowEle.getElementById('menu-toggle');
  const toggleButton = shadowEle.getElementById('toggleButton');

  if (!menu || !menuToggleCheckbox || !toggleButton) {
    console.error('Required elements not found:', {
      menu: !!menu,
      checkbox: !!menuToggleCheckbox,
      button: !!toggleButton
    });
    return;
  }

  const isMenuOpen = menu.classList.contains('translate-x-0');
  
  const settings = JSON.parse(localStorage.getItem('userSettings') || '{}');
  const isPushEnabled = settings.pushContent || false;

  if (isMenuOpen) {
    slideMenuClosed(menu, menuToggleCheckbox, toggleButton);
    if (isPushEnabled) {
      document.body.style.marginRight = '0';
      document.body.style.transition = 'margin-right 0.3s ease-in-out';
    }
  } else {
    slideMenuOpen(menu, menuToggleCheckbox, toggleButton);
    if (isPushEnabled) {
      if (window.innerWidth >= 1180) {
        document.body.style.marginRight = '400px'; // Match menu width
      } else {
        document.body.style.marginRight = '0';
      }
      document.body.style.transition = 'margin-right 0.3s ease-in-out';
    }
  }
}

/**
 * Open the panel if isStayOpen is true, and toggle it otherwise.
 * Unlike menu_slide, it does not push the page content aside.
 */
export function menu_slide_on(shadowEle, isStayOpen = false) {
  if (!shadowEle) {
    console.error('Shadow element is required');
    return;
  }

  const menu = shadowEle.getElementById('text-selection-menu');
  const menuToggleCheckbox = shadowEle.getElementById('menu-toggle');
  const toggleButton = shadowEle.getElementById('toggleButton');

  if (!menu || !menuToggleCheckbox || !toggleButton) {
    console.error('Required elements not found');
    return;
  }

  if (isStayOpen) {
    slideMenuOpen(menu, menuToggleCheckbox, toggleButton);
  } else {
    const isMenuOpen = menu.classList.contains('translate-x-0');
    if (isMenuOpen) {
      slideMenuClosed(menu, menuToggleCheckbox, toggleButton);
    } else {
      slideMenuOpen(menu, menuToggleCheckbox, toggleButton);
    }
  }
}

// Dispatches socratiq:study-open on window and menuOpened on the menu.
function slideMenuOpen(menu, checkbox, button) {
  if (!menu.classList.contains('transition-transform')) {
    menu.classList.add('transition-transform');
  }
  
  checkbox.checked = true;
  menu.classList.remove('translate-x-full');
  menu.classList.add('translate-x-0');
  if (window.innerWidth < 1180 && document.body.style.marginRight === '400px') {
    document.body.style.marginRight = '0';
  }
  window.dispatchEvent(new CustomEvent('socratiq:study-open'));
  
  menu.dispatchEvent(new CustomEvent('menuOpened'));
}

// Dispatches menuClosed on the menu. The caller resets the page margin.
function slideMenuClosed(menu, checkbox, button) {
  if (!menu.classList.contains('transition-transform')) {
    menu.classList.add('transition-transform');
  }
  
  checkbox.checked = false;
  menu.classList.remove('translate-x-0');
  menu.classList.add('translate-x-full');
  
  menu.dispatchEvent(new CustomEvent('menuClosed'));
}

export function shortcutKeys(shadowEle){
  const isModifierSlash = (e) =>
    (e.ctrlKey || e.metaKey) && e.key === '/';
  const isActiveWidget = () =>
    shadowEle?.host?.isConnected &&
    document.querySelector('#widget-chat-container')?.shadowRoot === shadowEle;

  // Quarto handles plain `/` search on keyup without checking modifiers.
  // Stop that bubble-phase handler only while SocratiQ owns Ctrl/Cmd + `/`.
  document.addEventListener('keyup', (e) => {
    if (isActiveWidget() && isModifierSlash(e)) {
      e.stopImmediatePropagation();
    }
  }, true);

  document.addEventListener('keydown', (e) => {
    if (isActiveWidget() && isModifierSlash(e)) {
      e.preventDefault();
      menu_slide(shadowEle);
      
      const menu = shadowEle.getElementById('text-selection-menu');
      const userInput = menu.querySelector('#user-input');
      if (userInput) {
        setTimeout(() => {
          userInput.focus();
        }, 100);
      }
    }
  })
}
