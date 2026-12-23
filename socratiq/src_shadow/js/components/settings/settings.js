import {bookVolume} from '../../../../src_shared/volume.mjs';
import {readLearnerPreferences, saveLearnerPreferences, clearLearnerPreferences, hasSavedLearnerPreferences} from '../../../../src_shared/preferences.js';
import { formatChapterTaxonomyPrompt } from '../../../../src_shared/taxonomy-map.js';
import { BYOK_PERSISTED_KEY, BYOK_PROVIDERS, byokNeedsKey, keepsStoredKey, readActiveByokConfig, saveByokConfig, clearByokConfig, startOpenRouterPKCE, completeOpenRouterPKCE, migrateSavedModel, normalizeProviderId, validateByokKeyFormat } from '../../../../src_shared/byok-provider.js';
import { CustomAPIAdapter } from '../../libs/agents/custom-api-adapter.js';
import {  showPopover } from "../../libs/utils/utils";
import { DropdownHandler } from './dropdown-handler.js';
import { enableTooltip } from '../tooltip/tooltip.js';


const difficultyLevels = ['🚲 Beginner', '🚗 Intermediate', '🚁 Advanced', '🛸 Bloom\'s Taxonomy'];

export class SettingsManager {
  constructor(shadowEle, isNoSlider=false) {
    this.allShadow = shadowEle;
    this.isNoSlider = isNoSlider;
    this.isInitializing = true;

    // Only initialize full settings if isNoSlider is false
    if (!isNoSlider) {
      this.shadowEle = shadowEle.querySelector("#modal1");
      this.settings = {
        sliderValue: 1,
        selectedDropdownValue: "",
        checkboxes: {},
        modalDisplayed: false,
        pushContent: false,
        customAPI: {
          provider: "",
          endpoint: "",
          model: "",
          apiKey: "",
          saveLocally: false,
          enabled: false
        }
      };
      this.loadSettings();
      this.initializeMenuBehavior();
    }
    this.isInitializing = false;
  }

  // Initialize settings from the UI components
  init() {
    this.isInitializing = true;
    if (!this.isNoSlider) {
      // Set up the slider
      const slider = this.shadowEle.querySelector("#understanding-slider");
      if (slider) {
        slider.addEventListener("input", (event) => {
          this.updateSlider(event.target.value);
        });
        this.updateSlider(slider.value);
      }

      // Set up checkboxes
      const checkboxes = this.shadowEle.querySelectorAll(
        'input[type="checkbox"]'
      );

      checkboxes.forEach((checkbox) => {
        // The personal AI form applies its own two boxes.
        if (["custom-api-toggle", "save-locally"].includes(checkbox.id)) return;
        checkbox.addEventListener("change", (event) => {
          this.updateCheckbox(checkbox.id, event.target.checked);
        });
        if (typeof this.settings.checkboxes[checkbox.id] === "boolean") {
          checkbox.checked = this.settings.checkboxes[checkbox.id];
        }
        this.updateCheckbox(checkbox.id, checkbox.checked);
      });

      // Initialize difficulty dropdowns
      this.initializeDifficultyDropdown();

      // Initialize difficulty dropdown toggle
      this.initializeDifficultyDropdownToggle();

      // Initialize custom API settings
      this.initializeCustomAPISettings();
      this.initializeLearnerPreferences();

      this.dispatchAndUpdate("init", true);
      this.dispatchAndUpdate_settings("init", true);
    } else {
      // When isNoSlider is true, only initialize dropdowns
      const difficultyDropdowns = this.allShadow.querySelectorAll('.difficulty-dropdown');
      difficultyDropdowns.forEach(dropdown => {
        this.initializeSingleDropdown(dropdown, true);
      });
    }
    this.isInitializing = false;
  }

  initializeLearnerPreferences() {
    const background = this.shadowEle.querySelector('#study-learner-background');
    const instructions = this.shadowEle.querySelector('#study-learner-instructions');
    if (!background || !instructions) return;
    const status = this.shadowEle.querySelector('#study-learner-status');
    const refresh = () => {
      const preferences = readLearnerPreferences();
      background.value = preferences.background;
      instructions.value = preferences.instructions;
    };
    refresh();
    window.addEventListener('socratiq:preferences-changed', () => {
      if (this.isSyncingLearnerPreferences) return;
      const preference = readLearnerPreferences();
      const level = ['beginner', 'intermediate', 'advanced'].indexOf(preference.level);
      if (this.settings.sliderValue !== level && !(this.settings.sliderValue === 3 && preference.level === 'advanced')) {
        const initializing = this.isInitializing;
        this.isInitializing = true;
        const slider = this.shadowEle.querySelector('#understanding-slider');
        if (slider) slider.value = String(level);
        this.updateSlider(level);
        this.isInitializing = initializing;
        if (!initializing) this.dispatchAndUpdate('learnerPreferences', level);
      }
      refresh();
    });
    this.shadowEle.querySelector('#study-learner-preferences summary').addEventListener('click', () => {
      if (!this.shadowEle.querySelector('#study-learner-preferences').open) refresh();
    });
    this.shadowEle.querySelector('#study-learner-save').addEventListener('click', () => {
      const result = saveLearnerPreferences({...readLearnerPreferences(), background: background.value, instructions: instructions.value});
      refresh();
      status.textContent = result.persisted ? 'Preferences saved in this browser.' : 'Preferences apply on this page. Browser storage is unavailable.';
    });
    this.shadowEle.querySelector('#study-learner-clear').addEventListener('click', () => {
      const result = clearLearnerPreferences();
      this.updateSlider(1);
      refresh();
      status.textContent = result.persisted ? 'Preferences cleared. Level reset to Intermediate.' : 'Preferences cleared for this page. Browser storage is unavailable.';
    });
  }

  // Dispatch highlight-menu event
  dispatchHighlightMenuEvent(isEnabled) {
    const event = new CustomEvent("highlight-menu-starts", {
      detail: { enabled: isEnabled },
    });
    window.dispatchEvent(event);
  }

  // Helper function to dispatch custom events and call alert
  dispatchAndUpdate(key, value) {
    // Dispatch custom event
    const event = new CustomEvent("aiActionCompleted", {
      detail: { type: "system_prompt", text: this.generateSystemPrompt() },
    });
    window.dispatchEvent(event);
    // if (key !== "init")
    //   alert(this.shadowEle, "Option " + key + " with value " + value + " is updated", "success");
  }

  dispatchAndUpdate_settings(key, value) {
    // Dispatch custom event
    const event = new CustomEvent("aiActionCompleted", {
      detail: {
        settings: this.generateSettings(), // the original query object used for the request
        type: "settings", // the type of AI action
      },
    });
    window.dispatchEvent(event);

    if (key !== "init" && !this.isInitializing) {
      let displayValue = value;
      if (typeof value === 'object' && value !== null) {
        if (key === "customAPI") {
          displayValue = value.provider ? `${value.provider} API` : "Custom API preferences";
        } else {
          displayValue = JSON.stringify(value);
        }
      }
      showPopover(this.shadowEle, "setting " + key + " with value " + displayValue + " is updated", "success");
    }
  }

  // Update slider value in the settings
  updateSlider(value) {
    this.settings.sliderValue = parseInt(value, 10);
    this.saveSettings();
    if (!this.isInitializing) {
      this.isSyncingLearnerPreferences = true;
      try {
        saveLearnerPreferences({...readLearnerPreferences(), level: ['beginner', 'intermediate', 'advanced', 'advanced'][this.settings.sliderValue]});
      } finally {this.isSyncingLearnerPreferences = false;}
      // Preserve the legacy Bloom mode while sharing its advanced calibration.
      if (this.settings.sliderValue === 3) this.saveSettings();
    }
    
    window.current_difficulty = this.settings.sliderValue;
    
    // Only dispatch if not initializing
    if (!this.isInitializing) {
      const event = new CustomEvent("aiActionCompleted", {
        detail: { 
          type: "system_prompt", 
          text: this.generateSystemPrompt()
        },
      });
      window.dispatchEvent(event);
    }

    // Update all difficulty dropdowns
    const currentLevelElements = this.allShadow.querySelectorAll('.current-difficulty-level');
    currentLevelElements.forEach(element => {
      element.textContent = difficultyLevels[value];
    });

    this.highlightDifficulty();
  }

  highlightDifficulty() {
    const difficultyLevelElements = this.shadowEle.querySelectorAll('.difficulty-level');
    difficultyLevelElements.forEach((level, index) => {
      if (index === this.settings.sliderValue) {
        level.classList.add('bg-blue-50', 'dark:bg-zinc-700', 'p-2', 'rounded');
      } else {
        level.classList.remove('bg-blue-50', 'dark:bg-zinc-700');
      }
    });
  }

  // Update dropdown value in the settings
  updateDropdown(value) {
    this.settings.selectedDropdownValue = value;
    // this.saveSettings(); // Save settings to local storage
    // this.dispatchAndUpdate_settings(
    //   "selectedDropdownValue",
    //   this.settings.selectedDropdownValue
    // );
  }

  // Update checkbox status in the settings
  updateCheckbox(id, isChecked) {
    this.settings.checkboxes[id] = isChecked;
    this.saveSettings(); // Save settings to local storage

    if (id === "show-answers") {
      this.dispatchAndUpdate(id, isChecked);
    } else {
      this.dispatchAndUpdate_settings(id, isChecked);
    }
  }

  generateSystemPrompt() {
    const understandingLevels = [
      "Beginner: Focus on foundational concepts, definitions, and straightforward applications in machine learning systems, suitable for learners with little to no prior knowledge.",
      "Intermediate: Emphasize problem-solving, system design, and practical implementations, targeting learners with a basic understanding of machine learning principles.",
      "Advanced: Challenge learners to analyze, innovate, and optimize complex machine learning systems, requiring deep expertise and a holistic grasp of advanced techniques.",
      "requesting Bloom's Taxonomy: You are an expert ML teacher using Bloom's Taxonomy: Create responses that progress through Bloom's levels: remember, understand, apply, analyze, evaluate, and create." //Bloom's Taxonomy: Bloom's Taxonomy is an educational framework ranking cognitive skills from basic recall to complex evaluation. https://en.wikipedia.org/wiki/Bloom%27s_taxonomy"
    ];

    const understanding = understandingLevels[this.settings.sliderValue] || "unknown level";
    
    this.highlightDifficulty();

    const showAnswers = this.settings.checkboxes["show-answers"];
    const useBlooms = this.settings.checkboxes["Apply-blooms-taxonomy"];

    const answersDescription = '';
    // Prompt generation also runs during startup and sync; it has no UI side effects.
    
    const volumeMatch = bookVolume();
    const volumeScope = {
      vol1: 'Ground explanations in Volume I (single-machine ML systems, the D·A·M Data-Algorithm-Machine taxonomy, and the iron law).',
      vol2: 'Ground explanations in Volume II (distributed fleet ML systems, the C³ Computation-Communication-Coordination taxonomy, and the fleet law).',
      vol3: 'Ground explanations in Volume III (agentic ML systems, H·S·A Harness-State-Action exposures, and invariant closure).',
      vol4: 'Ground explanations in Volume IV (physical AI systems crossing a causal boundary and action irreversibility).',
    }[volumeMatch] || 'Ground explanations in the Machine Learning Systems textbook taxonomy (D·A·M for single machines, C³ for fleets, H·S·A for agentic systems, and causal boundaries for physical AI).';

    const taxonomyGrounding = formatChapterTaxonomyPrompt(typeof window !== 'undefined' ? (window.location?.href || '') : '');

    return `Tailor your response for a: ${understanding}. ${volumeScope} ${taxonomyGrounding} ${answersDescription} ${useBlooms ? 'Apply Bloom\'s Taxonomy in your response structure.' : ''}`.replace(/\s+/g, ' ').trim();
  }

  generateSettings() {
    // Prepare the dropdown value description
    const llm_model = this.settings.selectedDropdownValue;

    // Check the checkbox for showing answers
    const show_progress = this.settings.checkboxes["show-chain-of-thought"];

    return { 
      llm_model: llm_model, 
      show_progress: show_progress,
      customAPI: this.settings.customAPI
    };
  }

  // Save settings to local storage. Only a personal AI change passes customAPI;
  // any other save keeps the stored record, which another tab may have cleared.
  saveSettings(customAPI) {
    // Initialization must not overwrite a damaged backup or partial legacy settings.
    if (this.isInitializing) return;
    try {
      const isGithubIo = typeof window !== "undefined" && String(window.location?.hostname || "").toLowerCase().endsWith(".github.io");
      // Read the stored record last, just before the write. saveByokConfig stores a remembered key.
      const snapshot = {...this.settings, customAPI: customAPI ? {...customAPI, apiKey: '', modelChecked: true} : this.storedCustomAPI()};
      if (snapshot.customAPI.saveLocally !== true || isGithubIo) snapshot.customAPI.apiKey = '';
      localStorage.setItem("userSettings", JSON.stringify(snapshot));
    } catch (error) {
      console.warn("Unable to persist settings:", error);
    }
  }

  storedCustomAPI() {
    try {
      const { customAPI } = JSON.parse(localStorage.getItem("userSettings"));
      if (customAPI && typeof customAPI === "object" && !Array.isArray(customAPI)) return customAPI;
    } catch { /* Nothing readable is stored yet. */ }
    return {...this.settings.customAPI, apiKey: "", modelChecked: true};
  }

  // Load settings from local storage
  loadSettings() {
    try {
      const savedSettings = localStorage.getItem("userSettings");
      if (savedSettings) {
        if (savedSettings.length > 65536) throw new Error("Settings exceed the supported size");
        const saved = JSON.parse(savedSettings);
        const isRecord = value => value !== null && typeof value === "object" && !Array.isArray(value);
        if (!isRecord(saved)) throw new Error("Invalid saved settings");
        const defaults = this.settings;
        this.settings = { ...saved, ...defaults };
        const slider = Number(saved.sliderValue);
        if (["number", "string"].includes(typeof saved.sliderValue) && saved.sliderValue !== "" && Number.isInteger(slider) && slider >= 0 && slider <= 3) {
          this.settings.sliderValue = slider;
        }
        for (const key of ["modalDisplayed", "pushContent"]) {
          if (typeof saved[key] === "boolean") this.settings[key] = saved[key];
        }
        if (typeof saved.selectedDropdownValue === "string" && saved.selectedDropdownValue.length <= 1024) {
          this.settings.selectedDropdownValue = saved.selectedDropdownValue;
        }
        if (isRecord(saved.checkboxes)) {
          for (const [key, value] of Object.entries(saved.checkboxes)) {
            if (!["__proto__", "constructor", "prototype"].includes(key) && typeof value === "boolean") {
              this.settings.checkboxes[key] = value;
            }
          }
        }
        if (isRecord(saved.customAPI)) {
          for (const [key, defaultValue] of Object.entries(defaults.customAPI)) {
            const value = saved.customAPI[key];
            if (typeof value === typeof defaultValue && (typeof value !== "string" || value.length <= 8192)) {
              this.settings.customAPI[key] = value;
            }
          }
          if (!saved.customAPI.modelChecked) this.settings.customAPI = migrateSavedModel(this.settings.customAPI);
        }
      }
    } catch (error) {
      console.warn("Using default settings; saved settings were left unchanged:", error);
    }

    const isGithubIo = typeof window !== "undefined" && String(window.location?.hostname || "").toLowerCase().endsWith(".github.io");
    if (this.settings.customAPI.saveLocally !== true || isGithubIo) this.settings.customAPI.apiKey = '';
    if (typeof readActiveByokConfig === "function") {
      const byok = readActiveByokConfig();
      if (byok?.enabled) {
        this.settings.customAPI = {
          provider: byok.provider === "openrouter" ? "open-router" : byok.provider,
          endpoint: byok.endpoint,
          model: byok.model,
          apiKey: byok.apiKey,
          saveLocally: Boolean(byok.saveLocally && !isGithubIo),
          enabled: true,
        };
      }
    }
    const preferenceLevel = readLearnerPreferences().level;
    // A valid shared preference takes precedence after reader edits.
    if (hasSavedLearnerPreferences() && !(this.settings.sliderValue === 3 && preferenceLevel === 'advanced')) this.settings.sliderValue = ['beginner', 'intermediate', 'advanced'].indexOf(preferenceLevel);
    window.current_difficulty = this.settings.sliderValue;
    
    const slider = this.shadowEle.querySelector("#understanding-slider");
    if (slider) {
      slider.value = this.settings.sliderValue;
      // Remove the dispatch from here since updateSlider will handle it
      
      // Update the visual highlighting for initial load
      this.highlightDifficulty();
    }
  }

  // Add these methods to your SettingsManager class
  initializeDifficultyDropdown() {
    const difficultyDropdowns = this.allShadow.querySelectorAll('.difficulty-dropdown');
    difficultyDropdowns.forEach(dropdown => {
    });
    // const dropdownHandler = new DropdownHandler(this.allShadow);
    
    difficultyDropdowns.forEach(dropdown => {
      if (!dropdown.dataset.initialized) {
        // Set initial difficulty level
        const currentLevel = dropdown.querySelector('.current-difficulty-level');
        if (currentLevel) {
          // Remove emoji for display
          currentLevel.textContent = difficultyLevels[this.settings.sliderValue].slice(2).trim();
        }

        // Add click handler for the dropdown button
        const button = dropdown.querySelector('button');
        const options = dropdown.querySelector('.difficulty-options');

        if (button) {
          button.addEventListener('click', (e) => {
            e.stopPropagation();
            options.classList.toggle('hidden'); // Toggle visibility
          });
        }

        // Mark this dropdown as initialized
        dropdown.dataset.initialized = true;

        // Close dropdown when clicking outside
        document.addEventListener('click', () => {
          options.classList.add('hidden');
        });
      }
    });
  }

  initializeSingleDropdown(dropdown, isRedo=false) {
    const dropdownHandler = new DropdownHandler(this.allShadow);
    // enableTooltip(dropdown, "Select a difficulty level to redo the AI response", this.allShadow);

    const currentLevel = dropdown.querySelector('.current-difficulty-level');
    
    // Only set initial text if not in noSlider mode
    if (currentLevel && !isRedo && !this.isNoSlider) {
      currentLevel.textContent = difficultyLevels[this.settings.sliderValue].slice(2).trim();
    }

    const button = dropdown.querySelector('button');
    enableTooltip(button, "Redo this AI response with this a new learner understanding level", this.allShadow);
    const options = dropdown.querySelector('.difficulty-options');

    if (button) {
      button.addEventListener('click', (e) => {
        e.stopPropagation();
        options.classList.toggle('hidden'); // Toggle visibility
      });
    }

    const optionElements = dropdown.querySelectorAll('.difficulty-option');
    optionElements.forEach((option, index) => {
      option.addEventListener('click', () => {
        // this.updateSlider(index);
        currentLevel.textContent = difficultyLevels[index].slice(2).trim();
        options.classList.add('hidden'); // Hide options after selection
        // Get the parent ai-message element
        const aiMessageComponent = dropdown.closest('.ai-message-chat');



        if (!aiMessageComponent) {
          console.error('Could not find parent AI message component');
          return;
        }


        // Create and inject progress element
        const progressElement = document.createElement('div');
        progressElement.id = 'progress';
        
        // Find the content container within aiMessageComponent
        const contentContainer = aiMessageComponent.querySelector('.markdown-preview-container');

        const shareButtonContainer = aiMessageComponent.querySelector('.copy-paste-share-btn-container');
        if (shareButtonContainer) {
          shareButtonContainer.remove();
        }



        if (contentContainer) {
          // Insert progress element before the content container
          contentContainer.parentNode.insertBefore(progressElement, contentContainer);
          
          // Find markdown preview container and add id
         
          contentContainer.id = 'markdown-preview';
        } else {
          console.error('Could not find content container in AI message');
          return;
        }



        dropdownHandler.handleDifficultySelection(dropdown, index, aiMessageComponent);
      });
    });

    dropdown.dataset.initialized = true;

    document.addEventListener('click', (e) => {
      if (!dropdown.contains(e.target)) {
        options.classList.add('hidden'); // Hide options when clicking outside
      }
    });
  }

  // Add this method to handle the push content toggle
  updatePushContent(isPushed) {
    this.settings.pushContent = isPushed;
    this.saveSettings();
    
    // If menu is currently open, update the margin immediately
    const menu = this.allShadow.querySelector('#text-selection-menu');
    const isMenuOpen = menu && menu.classList.contains('translate-x-0');
    
    if (isMenuOpen) {
      if (isPushed && window.innerWidth >= 1180) {
        document.body.style.marginRight = '400px';
      } else {
        document.body.style.marginRight = '0';
      }
      document.body.style.transition = 'margin-right 0.3s ease-in-out';
    } else if (window.innerWidth < 1180) {
      document.body.style.marginRight = '0';
    }
  }

  // Add as a class method
  initializeMenuBehavior() {
    const body = document.querySelector('#mybody');
    const menu = this.allShadow.querySelector('#text-selection-menu');
    const toggle = this.shadowEle.querySelector('#push-content-toggle');
    
    if (!toggle) {
      console.warn('Push content toggle not found');
      return;
    }
    
    // Load initial state from settings
    const isPushEnabled = this.settings.pushContent || false;
    
    // Set initial states
    toggle.checked = isPushEnabled;
    document.body.classList.toggle('push-content-enabled', isPushEnabled);
    document.body.classList.toggle('push-content-disabled', !isPushEnabled);
    
    // Handle toggle changes
    toggle.addEventListener('change', (e) => {
      const isPushed = e.target.checked;
      this.updatePushContent(isPushed);
    });
    
    // Listen for menu display mode changes
    window.addEventListener('menuDisplayModeChanged', (e) => {
      const isPushed = e.detail.pushContent;
      document.body.classList.toggle('push-content-enabled', isPushed);
      document.body.classList.toggle('push-content-disabled', !isPushed);
    });
    
    // Update classes when menu opens/closes
    const menuToggle = this.allShadow.querySelector('#menu-toggle');
    if (menuToggle) {
      menuToggle.addEventListener('change', (e) => {
        document.body.classList.toggle('menu-open', e.target.checked);
      });
    }
  }

  // Initialize difficulty dropdown toggle
  initializeDifficultyDropdownToggle() {
    const dropdownToggle = this.shadowEle.querySelector('#difficulty-dropdown-toggle');
    const difficultyContent = this.shadowEle.querySelector('#difficulty-content');
    
    if (!dropdownToggle || !difficultyContent) {
      console.warn('Difficulty dropdown elements not found');
      return;
    }
    
    // Set initial state - collapsed by default
    difficultyContent.classList.add('difficulty-content-collapsed');
    difficultyContent.classList.remove('difficulty-content-expanded');
    
    // Handle toggle click
    dropdownToggle.addEventListener('click', () => {
      const isCollapsed = difficultyContent.classList.contains('difficulty-content-collapsed');
      
      if (isCollapsed) {
        // Expand
        difficultyContent.classList.remove('difficulty-content-collapsed');
        difficultyContent.classList.add('difficulty-content-expanded');
        dropdownToggle.classList.add('rotated');
      } else {
        // Collapse
        difficultyContent.classList.remove('difficulty-content-expanded');
        difficultyContent.classList.add('difficulty-content-collapsed');
        dropdownToggle.classList.remove('rotated');
      }
    });
  }

  // Initialize custom API settings
  initializeCustomAPISettings() {
    const customApiToggle = this.shadowEle.querySelector("#custom-api-toggle");
    const customApiConfig = this.shadowEle.querySelector("#custom-api-config");
    const defaultApiInfo = this.shadowEle.querySelector("#default-api-info");
    const providerSelect = this.shadowEle.querySelector("#ai-provider");
    const modelInput = this.shadowEle.querySelector("#api-model");
    const endpointInput = this.shadowEle.querySelector("#api-endpoint");
    const apiKeyInput = this.shadowEle.querySelector("#api-key");
    const saveLocallyCheckbox = this.shadowEle.querySelector("#save-locally");
    const resetButton = this.shadowEle.querySelector("#reset-custom-api");
    const openRouterSsoButton = this.shadowEle.querySelector("#study-openrouter-sso");
    const portalLink = this.shadowEle.querySelector("#study-api-key-portal");
    
    if (!customApiToggle || !customApiConfig || !defaultApiInfo || !providerSelect || !modelInput || !endpointInput || !apiKeyInput || !saveLocallyCheckbox || !resetButton) {
      console.warn('Custom API elements not found in settings modal');
      return;
    }

    // The form can hold an unfinished change. this.settings.customAPI is what requests use.
    const readForm = () => ({
      provider: providerSelect.value,
      endpoint: endpointInput.value.trim(),
      model: modelInput.value,
      apiKey: apiKeyInput.value.trim(),
      saveLocally: saveLocallyCheckbox.checked,
      enabled: customApiToggle.checked,
    });
    const serviceOf = ({ provider, endpoint }) => {
      try {
        const { protocol, host } = new URL(endpoint);
        return { provider, origin: `${protocol}//${host}` };
      } catch { return { provider, origin: "" }; }
    };
    const sameService = (a, b) => a.provider === b.provider && a.origin === b.origin;
    let keyService = { provider: "", origin: "" };

    const refreshLabels = () => {
      const specOf = provider => BYOK_PROVIDERS[normalizeProviderId(provider)] || BYOK_PROVIDERS["google-gemini"];
      if (portalLink) {
        const { portalUrl, portalLabel } = specOf(providerSelect.value);
        if (portalUrl) {
          portalLink.href = portalUrl;
          portalLink.textContent = portalLabel || "Get API key ↗";
        }
        portalLink.style.display = portalUrl ? "" : "none";
      }
      const { enabled, provider, model } = this.settings.customAPI;
      const statusNode = this.allShadow?.querySelector?.("#study-model-status");
      const connectBtn = this.allShadow?.querySelector?.("#open-byok-settings");
      if (statusNode) {
        const { shortLabel } = specOf(provider);
        if (!enabled || !provider) statusNode.textContent = "Free shared model";
        else if (byokNeedsKey(this.settings.customAPI)) statusNode.textContent = `${shortLabel} needs its API key`;
        else statusNode.textContent = `Connected: ${shortLabel}${model ? ` (${model})` : ""}`;
      }
      if (connectBtn) {
        connectBtn.textContent = enabled && provider ? "Manage model" : "Connect your own Gemini / Claude";
      }
    };

    const showActive = () => {
      const active = this.settings.customAPI;
      customApiToggle.checked = Boolean(active.enabled);
      providerSelect.value = active.provider || "";
      modelInput.value = active.model || "";
      endpointInput.value = active.endpoint || "";
      apiKeyInput.value = active.apiKey || "";
      saveLocallyCheckbox.checked = Boolean(active.saveLocally);
      keyService = serviceOf(readForm());
      this.updateCustomAPIUI(customApiToggle.checked, customApiConfig, defaultApiInfo);
      refreshLabels();
    };
    showActive();

    // A key belongs to one provider at one address, so it never follows a change of
    // either. A key entered before both were chosen goes to the first one chosen.
    const matchKeyToService = () => {
      const service = serviceOf(readForm());
      if (sameService(service, keyService)) return;
      const providerMoved = service.provider !== keyService.provider && (keyService.provider || keyService.origin);
      if (providerMoved || (keyService.origin && service.origin !== keyService.origin)) {
        apiKeyInput.value = "";
        saveLocallyCheckbox.checked = false;
      }
      keyService = service;
      const active = this.settings.customAPI;
      if (active.enabled && !apiKeyInput.value && sameService(service, serviceOf(active))) {
        apiKeyInput.value = active.apiKey;
        saveLocallyCheckbox.checked = active.saveLocally;
      }
    };

    const missingFrom = form => {
      if (!form.provider) return "Choose an AI provider to finish this change.";
      try { CustomAPIAdapter._getEndpointForProvider(form); } catch (error) { return error.message; }
      return byokNeedsKey(form) ? "Enter an API key to finish this change." : "";
    };

    // Apply the form in one step once the service has what it needs. Until then
    // requests, storage and the reader panel keep the current settings.
    const applyForm = ({ closing } = {}) => {
      matchKeyToService();
      const form = readForm();
      const active = this.settings.customAPI;
      if (Object.keys(form).every(key => form[key] === active[key])) return;
      // An empty field for the service in use means the reader erased its key.
      const erased = form.enabled && !form.apiKey && active.enabled && active.apiKey && sameService(serviceOf(form), serviceOf(active));
      if (erased) {
        form.saveLocally = false;
      } else if (form.enabled) {
        const missing = missingFrom(form);
        if (missing) {
          if (!closing) showPopover(this.shadowEle, `${missing} Your current settings stay active until then.`, "info");
          return;
        }
      } else {
        // Turning the personal model off removes its key.
        form.apiKey = apiKeyInput.value = "";
        form.saveLocally = false;
      }
      if (!this.updateCustomAPI(form.provider, form.endpoint, form.model, form.apiKey, form.saveLocally, form.enabled)) return;
      saveLocallyCheckbox.checked = this.settings.customAPI.saveLocally;
      refreshLabels();
    };

    // Add change listeners
    customApiToggle.addEventListener("change", (e) => {
      this.updateCustomAPIUI(e.target.checked, customApiConfig, defaultApiInfo);
      if (e.target.checked && !providerSelect.value) {
        providerSelect.value = "google-gemini";
        this.handleProviderChange("google-gemini", modelInput, endpointInput);
      }
      refreshLabels();
      applyForm();
    });
    
    providerSelect.addEventListener("change", (e) => {
      const active = this.settings.customAPI;
      if (active.enabled && e.target.value === active.provider) {
        showActive();
        return;
      }
      this.handleProviderChange(e.target.value, modelInput, endpointInput);
      refreshLabels();
      applyForm();
    });
    
    modelInput.addEventListener("input", applyForm);
    // Wait for the whole address or key: a half-typed one is not the reader's choice.
    endpointInput.addEventListener("change", applyForm);
    apiKeyInput.addEventListener("change", applyForm);
    saveLocallyCheckbox.addEventListener("change", applyForm);

    // Closing keeps a finished change and drops an unfinished one.
    this.shadowEle.addEventListener("socratiq:settings-closed", () => {
      applyForm({ closing: true });
      showActive();
    });
    
    resetButton.addEventListener("click", () => {
      this.resetCustomAPISettings();
      showActive();
    });

    openRouterSsoButton?.addEventListener("click", () => {
      if (typeof startOpenRouterPKCE === "function") {
        void startOpenRouterPKCE().catch((err) => {
          showPopover(this.shadowEle, err?.message || "Could not start OpenRouter SSO", "error");
        });
      }
    });

    if (typeof window !== "undefined") {
      const loadActive = () => {
        const cfg = readActiveByokConfig();
        const next = {
          provider: cfg.enabled ? (cfg.provider === "openrouter" ? "open-router" : cfg.provider) : "",
          endpoint: cfg.enabled ? cfg.endpoint : "",
          model: cfg.enabled ? cfg.model : "",
          apiKey: cfg.enabled ? cfg.apiKey : "",
          saveLocally: Boolean(cfg.enabled && cfg.saveLocally),
          enabled: Boolean(cfg.enabled),
        };
        const active = this.settings.customAPI;
        // Nothing changed for this tab, so an unfinished form stays.
        if (!next.enabled && !active.enabled && !active.apiKey) return;
        if (Object.keys(next).every(key => next[key] === active[key])) return;
        this.settings.customAPI = next;
        showActive();
        this.dispatchAndUpdate_settings("init", true);
      };
      window.addEventListener("socratiq:byok-changed", () => {
        if (!this.isSyncingByok) loadActive();
      });
      // Another tab connected, changed or removed the personal model. A tab with its own session key keeps it.
      window.addEventListener("storage", ({ key }) => {
        if ([null, BYOK_PERSISTED_KEY, "userSettings"].includes(key)) loadActive();
      });
    }
  }

  // Handle provider change and auto-fill endpoint and model
  handleProviderChange(provider, modelInput, endpointInput) {
    const defaults = BYOK_PROVIDERS[normalizeProviderId(provider)];
    if (defaults) {
      // Always auto-fill when provider changes. Study Tools speaks Ollama's native API.
      endpointInput.value = provider === 'ollama' ? 'http://localhost:11434/api/generate' : defaults.endpoint;
      modelInput.value = defaults.defaultModel;
    } else if (provider === '') {
      // Clear fields when no provider is selected
      endpointInput.value = '';
      modelInput.value = '';
    }
  }

  // Update custom API UI based on toggle state
  updateCustomAPIUI(enabled, customApiConfig, defaultApiInfo) {
    if (enabled) {
      customApiConfig.classList.remove('hidden');
      defaultApiInfo.classList.add('hidden');
    } else {
      customApiConfig.classList.add('hidden');
      defaultApiInfo.classList.remove('hidden');
    }
  }

  // Reset custom API settings to defaults
  resetCustomAPISettings() {
    this.settings.customAPI = {
      provider: "",
      endpoint: "",
      model: "",
      apiKey: "",
      saveLocally: false,
      enabled: false
    };
    
    this.saveSettings(this.settings.customAPI);
    if (typeof clearByokConfig === "function") {
      this.isSyncingByok = true;
      try { clearByokConfig(); } finally { this.isSyncingByok = false; }
    }
    this.dispatchAndUpdate_settings("customAPI", this.settings.customAPI);
    
    showPopover(this.shadowEle, "Custom API settings reset to defaults", "success");
  }

  // Update custom API configuration
  updateCustomAPI(provider, endpoint, model, apiKey, saveLocally, enabled) {
    if (enabled && apiKey && typeof validateByokKeyFormat === "function") {
      const check = validateByokKeyFormat(provider || "google-gemini", apiKey);
      if (!check.valid) {
        showPopover(this.shadowEle, check.reason, "error");
        return false;
      }
    }
    const previous = this.settings.customAPI;
    this.settings.customAPI = {
      provider: provider || "",
      endpoint: endpoint || "",
      model: model || "",
      apiKey: apiKey || "",
      saveLocally: saveLocally || false,
      enabled: enabled || false
    };
    
    // A key that another tab stored since stays, and this tab keeps its own for the session.
    const keepStored = typeof keepsStoredKey === "function" && keepsStoredKey(previous, this.settings.customAPI);
    if (keepStored) this.settings.customAPI.saveLocally = false;
    this.saveSettings(keepStored ? undefined : this.settings.customAPI);
    if (typeof saveByokConfig === "function") {
      this.isSyncingByok = true;
      try {
        saveByokConfig({
          enabled: Boolean(enabled),
          provider: provider || "google-gemini",
          endpoint: endpoint || "",
          model: model || "",
          apiKey: apiKey || "",
          saveLocally: this.settings.customAPI.saveLocally,
        }, { keepStored });
      } finally {
        this.isSyncingByok = false;
      }
    }
    this.dispatchAndUpdate_settings("customAPI", this.settings.customAPI);
    // With this tab's key erased, use the service that another tab remembered.
    if (keepStored && !apiKey) window.dispatchEvent(new Event("socratiq:byok-changed"));
    
    // Show success message
    if (enabled && previous.apiKey && typeof byokNeedsKey === "function" && byokNeedsKey(this.settings.customAPI)) {
      showPopover(this.shadowEle, "API key removed. Enter a new key, or turn off Custom API to use the shared service.", "info");
    } else if (enabled && provider && endpoint) {
      showPopover(this.shadowEle, `Custom API configured: ${this.settings.customAPI.provider}`, "success");
    } else if (!enabled) {
      showPopover(this.shadowEle, "Using SocratiQ default AI providers", "success");
    }
    return true;
  }
}

export function setupModal(shadowEle) {
  const modal = shadowEle.querySelector("#modal1");
  const settingsBtn = shadowEle.querySelector("#settings-btn");
  enableTooltip(settingsBtn, "Open settings", shadowEle);
  const closeBtn = modal.querySelector("#close-btn");

  // Create overlay inside the shadow DOM instead of document body
  const overlay = document.createElement("div");
  overlay.classList.add("settings-modal-overlay");
  overlay.style.cssText = `
    position: fixed;
    top: 0;
    left: 0;
    right: 0;
    bottom: 0;
    width: 100vw;
    height: 100vh;
    background-color: rgba(0, 0, 0, 0.5);
    z-index: 99999; /* Increased z-index to be higher than the menu */
    display: none;
    pointer-events: auto; /* Ensure clicks are captured */
  `;

  // Style the modal to appear above the overlay
  modal.style.cssText = `
    position: fixed;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: min(480px, 92vw);
    height: fit-content;
    z-index: 100000; /* Higher than overlay */
    display: none;
    max-height: 92vh;
    overflow-y: auto;
    border-radius: 0.5rem;
    box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.25);
    pointer-events: auto;
  `;

  // Append overlay to shadow root instead of document body
  shadowEle.appendChild(overlay);

  const toggleModal = () => {
    if (modal.style.display === "block") {
      closeModal();
      return;
    }
    modal.style.display = "block";
    overlay.style.display = "block";
    document.body.style.overflow = "hidden";
    // Ensure the overlay is above all shadow DOM content
    overlay.style.position = "fixed";
    overlay.style.zIndex = "99999";
  };

  const closeModal = () => {
    modal.dispatchEvent(new Event("socratiq:settings-closed"));
    modal.style.display = "none";
    overlay.style.display = "none";
    document.body.style.overflow = ""; // Restore body scrolling
  };

  // Event listeners
  settingsBtn.addEventListener("click", toggleModal);
  const openByokBtn = shadowEle.querySelector("#open-byok-settings");
  openByokBtn?.addEventListener("click", () => {
    if (modal.style.display !== "block") toggleModal();
    const toggle = modal.querySelector("#custom-api-toggle");
    if (toggle && !toggle.checked) {
      toggle.checked = true;
      toggle.dispatchEvent(new Event("change", { bubbles: true }));
    }
    const keyField = modal.querySelector("#api-key");
    keyField?.focus();
  });
  closeBtn.addEventListener("click", closeModal);
  overlay.addEventListener("click", closeModal);
  
  // Prevent modal from closing when clicking inside it
  modal.addEventListener("click", (event) => {
    event.stopPropagation();
  });

  // Close modal with Escape key
  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && modal.style.display === "block") {
      closeModal();
    }
  });

  // Clean up function to remove overlay when needed
  return () => {
    if (overlay && overlay.parentNode) {
      overlay.parentNode.removeChild(overlay);
    }
  };
}
