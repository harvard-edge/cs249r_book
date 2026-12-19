import {tourOptions} from './tour-options.js';
import { Boarding } from "boarding.js";
import {ensureBoardingStyles} from '../../libs/utils/boarding-styles.js';

const SR_ONBOARDING_KEY = 'socratiq_sr_onboarding_completed';

export class SROnboardingHandler {
    constructor(srModal, shadowRoot) {
        this.srModal = srModal;
        this.shadowRoot = shadowRoot;
        this.boarding = null;
        this.isOnboardingActive = false;
    }

    hasCompletedOnboarding() {
        return localStorage.getItem(SR_ONBOARDING_KEY) !== null;
    }

    getElement(selector) {
        return this.shadowRoot.querySelector(selector);
    }

    initializeOnboarding() {
        if (this.hasCompletedOnboarding() || this.isOnboardingActive) {
            return;
        }

        this.isOnboardingActive = true;

        this.boarding = new Boarding(tourOptions(
            this.shadowRoot, 'sr-onboarding', () => this.completeOnboarding()
        ));

        const steps = [
            {
                element: this.getElement('#sr-modal-content-container-controls'),
                popover: {
                    title: 'Welcome to Spaced Repetition!',
                    description: 'Spaced repetition is a learning technique that helps you remember information more effectively by reviewing cards at increasing intervals. Cards you find difficult will appear more frequently, while those you know well will appear less often. This scientifically-proven method optimizes your learning and long-term retention.',
                    position: 'left',
                    alignment: 'start',
                },
                overlay: false
            },
            // {
            //     element: this.getElement('#sr-sidebar'),
            //     popover: {
            //         title: 'Organize Your Learning',
            //         description: 'Use decks and tags to organize your flashcards. Group related cards together for focused study sessions.',
            //         position: 'right'
            //     }
            // },
            {
                element: this.getElement('#dashboardSearch'),
                popover: {
                    title: 'Quick Search',
                    description: 'Easily find specific cards by searching through your entire collection.',
                    prefferedSide: 'bottom'
                }
            },
            {
                element: this.getElement('#showAddCard'),
                popover: {
                    title: 'Create New Cards',
                    description: 'Click here to add new flashcards to your collection! 📝',
                    prefferedSide: 'left'
                }
            },
            {
                element: this.getElement('#sr-modal-content-container-controls'),
                popover: {
                    title: 'Use Tags',
                    description: 'Organize your cards with #tags - just type # anywhere in your text! 🏷️',
                    prefferedSide: 'bottom'
                }
            },
            {
                element: this.getElement('#sr-modal-content-container'),
                popover: {
                    title: 'Markdown Support',
                    description: 'Style your text with **bold**, *italic*, and `code` using Markdown! ✨',
                    prefferedSide: 'right'
                }
            },
        
            {
                element: this.getElement('#progressBar').parentElement,
                popover: {
                    title: 'Track Your Progress',
                    description: 'Monitor your learning progress with this bar. It shows how many cards you\'ve mastered.',
                    position: 'bottom'
                }
            },
            {
                element: this.getElement('#showStats'),
                popover: {
                    title: 'Learning Statistics',
                    description: 'View detailed statistics about your learning progress and card performance.',
                    prefferedSide: 'bottom'
                }
            },
            {
                element: this.getElement('#showViz'),
                popover: {
                    title: 'Interactive Visualization',
                    description: 'Explore your flashcards in an interactive visual format.',
                    prefferedSide: 'bottom'
                }
            },
           
        ];

        
        const validSteps = steps.filter(step => step.element !== null);
        if (validSteps.length !== steps.length) {
            console.error("Some elements not found, skipping onboarding");
            this.completeOnboarding();
            return;
        }

        this.boarding.defineSteps(validSteps);
    }

    startOnboarding() {
        ensureBoardingStyles();
        if (!this.hasCompletedOnboarding() && this.boarding) {
            
            setTimeout(() => {
                try {
                    localStorage.setItem(SR_ONBOARDING_KEY, 'pending');
                    this.boarding.start();
                } catch (error) {
                    console.error("Error starting boarding:", error);
                    this.completeOnboarding();
                    const popovers = this.shadowRoot.querySelectorAll('.sr-onboarding');
                    popovers.forEach(p => p.remove());
                }
            }, 1000);
        }
    }

    completeOnboarding() {
        localStorage.setItem(SR_ONBOARDING_KEY, new Date().toISOString());
        this.isOnboardingActive = false;
        
        window.dispatchEvent(new CustomEvent('sr-onboarding-completed', {
            detail: {
                timestamp: new Date().toISOString()
            }
        }));
    }

    // For testing/development
    resetOnboarding() {
        localStorage.removeItem(SR_ONBOARDING_KEY);
    }
}
