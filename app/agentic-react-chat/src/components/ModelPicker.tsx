import React, { useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';

import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { t } from '../i18n.js';
import { reactive } from '../reactivity.js';
import { cx } from '../styles.js';
import type { AgentHarness, EffortLevel, HarnessBilling } from '../types.js';

/** Props for `ModelPicker`. */
export interface ModelPickerProps {
    thread: ThreadViewModel;
}

/** A button showing the model and effort level of the next prompt, which opens a popup with three
 *  lists: the harnesses (as icons, if there are several), the models of the chosen harness that are
 *  enabled in Settings, and the effort levels of the chosen model. Choosing a harness chooses its
 *  default model (`ModelCatalog.getDefaultModel`), and choosing a model chooses its default
 *  effort level (`ThreadViewModel.setModel`). Above the lists, it tells how the chosen harness is
 *  billed (`ModelCatalog.getBilling`), if known. The popup keeps its width and its right edge, which
 *  is next to the Send button, so it doesn't move as choices change. */
export const ModelPicker = reactive(function ModelPicker(p: ModelPickerProps) {
    const thread = p.thread;
    const models = thread.vm.models;
    const [open, setOpen] = useState(false);
    const buttonRef = useRef<HTMLButtonElement>(null);
    const popupRef = useRef<HTMLDivElement>(null);
    useLayoutEffect(() => {
        const popup = popupRef.current;
        if (popup) {
            popup.style.right = '0px';
            const bounds = popup.getBoundingClientRect();
            const shift = Math.min(bounds.left - 8, Math.max(0, bounds.right - window.innerWidth + 8));
            popup.style.right = `${shift}px`;
        }
    });
    useLayoutEffect(() => {
        if (open) {
            focusSelectedOption(popupRef.current);
        }
    }, [open]);
    const choices = listModelChoices(thread);
    const efforts = listEffortChoices(thread, thread.harness.id, thread.model);
    const currentKey = makeChoiceKey(thread.harness.id, thread.model);
    const harnesses = models.harnesses.filter(harness => choices.some(choice => choice.harness === harness));
    const billing = models.getBilling(thread.harness.id);
    const billingText = billing && describeBilling(billing);
    const needsSignIn = billing?.kind === 'signedOut' || billing?.kind === 'metered';
    const canSignIn = needsSignIn && !!thread.harness.signInCommand && !!thread.vm.terminals;
    if (choices.length <= 1 && efforts.length === 0 && !billingText) {
        return null;
    }
    const modelLabel = choices.find(choice => choice.key === currentKey)?.label
        ?? thread.model ?? getHarnessName(thread.harness);
    const label = efforts.length > 0 ? `${modelLabel} · ${getEffortLabel(thread.effort)}` : modelLabel;

    return (
        <div className="arc-model-picker" onKeyDown={onKeyDown} onBlur={e => {
            if (!e.currentTarget.contains(e.relatedTarget)) {
                setOpen(false);
            }
        }}>
            <button ref={buttonRef} type="button" className="arc-select arc-model-picker-btn" aria-haspopup="dialog"
                aria-expanded={open} title={t('Model and effort')} onClick={toggle}>
                {label} ▾
            </button>
            {open && (
                <div className="arc-model-popup" role="dialog" aria-label={t('Model and effort')}
                    ref={popupRef}>
                    {billing && billingText && (
                        <div className={cx('arc-model-popup-billing', `arc-billing-${billing.kind}`)}>
                            {billingText}
                            {canSignIn && (
                                <button type="button" className="arc-model-popup-sign-in" onClick={signIn}>
                                    {t('Sign in')}
                                </button>
                            )}
                        </div>
                    )}
                    <div className="arc-model-popup-lists">
                        {harnesses.length > 1 && (
                            <div className="arc-model-popup-list arc-model-popup-harnesses" role="listbox"
                                aria-label={t('Harness')}>
                                {harnesses.map(harness => renderOption(harness.id,
                                    <HarnessIcon harness={harness} />, harness === thread.harness,
                                    () => chooseHarness(harness), getHarnessTitle(harness)))}
                            </div>
                        )}
                        {choices.length > 1 && (
                            <div className="arc-model-popup-list arc-model-popup-models" role="listbox"
                                aria-label={t('Model')}>
                                {choices.filter(choice => choice.harness === thread.harness).map(choice => (
                                    renderOption(choice.key, choice.label, choice.key === currentKey,
                                        () => thread.setModel(choice.model, choice.harness.id), choice.label)))}
                            </div>
                        )}
                        {efforts.length > 0 ? (
                            <div className="arc-model-popup-list arc-model-popup-efforts" role="listbox"
                                aria-label={t('Effort')}>
                                {efforts.map(effort => renderOption(effort ?? '', getEffortLabel(effort),
                                    effort === thread.effort, () => {
                                        thread.setEffort(effort);
                                        close();
                                    }))}
                            </div>
                        ) : choices.length > 1 && <div className="arc-model-popup-list arc-model-popup-efforts" />}
                    </div>
                </div>
            )}
        </div>
    );

    function renderOption(key: string, content: ReactNode, selected: boolean, choose: () => void, title?: string) {
        return (
            <div key={key} role="option" aria-selected={selected} tabIndex={selected ? 0 : -1} title={title}
                aria-label={title} className="arc-model-popup-option" onClick={choose}>
                {content}
            </div>
        );
    }

    function toggle() {
        // Signing in from a terminal can change the account while this picker is closed
        if (!open && needsSignIn) {
            void models.refreshBilling(thread.harness.id);
        }
        setOpen(!open);
    }

    /** Runs the harness's sign-in command in a new terminal. */
    function signIn() {
        const harness = thread.harness;
        thread.openTerminal(t('Sign in: {name}', { name: getHarnessName(harness) }),
            `${harness.signInCommand}\r`);
        close();
    }

    function getHarnessTitle(harness: AgentHarness): string {
        const billing = models.getBilling(harness.id);
        const description = billing && describeBilling(billing);
        return description ? `${getHarnessName(harness)} (${description})` : getHarnessName(harness);
    }

    function chooseHarness(harness: AgentHarness) {
        if (harness !== thread.harness) {
            thread.setModel(models.getDefaultModel(harness.id), harness.id);
        }
    }

    function close() {
        setOpen(false);
        buttonRef.current?.focus();
    }

    /** Escape closes the popup; in it, Up and Down move within a list, Left and Right move to the
     *  chosen option of the adjacent list, and Enter or Space chooses. */
    function onKeyDown(e: KeyboardEvent<HTMLDivElement>) {
        const option = e.target instanceof HTMLElement ? e.target.closest<HTMLElement>('[role=option]') : null;
        const list = option?.closest('[role=listbox]');
        const lists = [...e.currentTarget.querySelectorAll<HTMLElement>('[role=listbox]')];
        if (e.key === 'Escape' && open) {
            close();
        } else if (option && list && (e.key === 'ArrowDown' || e.key === 'ArrowUp')) {
            const options = [...list.querySelectorAll<HTMLElement>('[role=option]')];
            options[options.indexOf(option) + (e.key === 'ArrowDown' ? 1 : -1)]?.focus();
        } else if (option && list && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
            const other = lists[lists.indexOf(list as HTMLElement) + (e.key === 'ArrowRight' ? 1 : -1)];
            if (other) {
                focusSelectedOption(other);
            }
        } else if (option && (e.key === 'Enter' || e.key === ' ')) {
            option.click();
        } else {
            return;
        }
        e.preventDefault();
    }
});

/** Shows `AgentHarness.icon`, or else the initials of the harness's name. */
export function HarnessIcon(p: { harness: AgentHarness }) {
    const icon = p.harness.icon;
    return icon?.trimStart().startsWith('<svg')
        ? <span className="arc-harness-icon" aria-hidden="true" dangerouslySetInnerHTML={{ __html: icon }} />
        : icon
        ? <img className="arc-harness-icon" src={icon} alt="" />
        : <span className="arc-harness-icon arc-harness-initials" aria-hidden="true">
            {getInitials(getHarnessName(p.harness))}
        </span>;
}

/** Describes how a harness is billed, e.g. "Claude Max · me@example.com" or "Billed per token:
 *  OpenAI API key" (`undefined` if nothing is known). */
export function describeBilling(billing: HarnessBilling): string | undefined {
    const { kind, label } = billing;
    const description = kind === 'signedOut' ? t('Not signed in')
        : kind === 'metered' ? (label ? t('Billed per token: {label}', { label }) : t('Billed per token'))
        : kind === 'unmetered' ? label ?? t('Free to use')
        : kind === 'subscription' ? label ?? t('Subscription')
        : label;
    return description && billing.account ? `${description} · ${billing.account}` : description;
}

/** Gets the display name of an effort level (`undefined`: the model's default). */
export function getEffortLabel(effort: EffortLevel | undefined): string {
    return t(effort ? EFFORT_LABELS[effort] : 'Default');
}

/** Lists the effort levels a user can choose for a model, starting with `undefined` ("Default") if
 *  the model's default level is unknown (`ModelCatalog.getDefaultEffort`): first, so that it's
 *  farthest from the picker's button, below the bottom-aligned list. */
export function listEffortChoices(
    thread: ThreadViewModel,
    harnessId: string,
    model: string | undefined,
): readonly (EffortLevel | undefined)[] {
    const efforts = thread.vm.models.getEfforts(harnessId, model);
    const hasDefault = !!thread.vm.models.getDefaultEffort(harnessId, model);
    return efforts.length > 0 && !hasDefault ? [undefined, ...efforts] : efforts;
}

/** Gets the display name of a harness. */
export function getHarnessName(harness: AgentHarness): string {
    return harness.name ?? harness.id;
}

const EFFORT_LABELS: Record<EffortLevel, string> = {
    none: 'Off',
    minimal: 'Minimal',
    low: 'Low',
    medium: 'Medium',
    high: 'High',
    xhigh: 'Extra high',
    max: 'Max',
};

interface ModelChoice {
    key: string;
    harness: AgentHarness;
    /** `undefined` for the default model of a harness that lists none. */
    model: string | undefined;
    label: string;
}

/** Lists the shown models of each harness (or the harness itself if it lists none), and the
 *  chosen model even if it is hidden. */
function listModelChoices(thread: ThreadViewModel): ModelChoice[] {
    const models = thread.vm.models;
    return models.harnesses.flatMap((harness): ModelChoice[] => {
        const listed = models.models.filter(model => model.harnessId === harness.id);
        const choices = listed.length > 0
            ? listed.map(model => ({
                key: makeChoiceKey(harness.id, model.id), harness, model: model.id, label: model.name ?? model.id,
            }))
            : [{
                key: makeChoiceKey(harness.id, undefined), harness, model: undefined, label: getHarnessName(harness),
            }];
        return choices.filter(choice => models.isModelShown(harness.id, choice.model)
            || (harness === thread.harness && choice.model === thread.model));
    });
}

/** Gets the first letters of the first two words of `name`, e.g. "CC" for "Claude Code". */
function getInitials(name: string): string {
    return name.split(/[\s_-]+/).filter(Boolean).slice(0, 2).map(word => word[0]!.toUpperCase()).join('');
}

function makeChoiceKey(harnessId: string, model: string | undefined): string {
    return `${harnessId}\n${model ?? ''}`;
}

/** Focuses the chosen option of `parent` (or its first option). */
function focusSelectedOption(parent: HTMLElement | null) {
    const option = parent?.querySelector<HTMLElement>('[role=option][aria-selected=true]')
        ?? parent?.querySelector<HTMLElement>('[role=option]');
    option?.focus();
}
