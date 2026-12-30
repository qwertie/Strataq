import type {} from '@loyc/hydral-html';
import { c, m, type ElementKeyEvent } from '@loyc/hydral/react';
import React, { useLayoutEffect, useRef, useState, type FocusEvent, type KeyboardEvent, type ReactNode } from 'react';

import { Slot } from '../config.js';
import type { ThreadViewModel } from '../core/ThreadViewModel.js';
import { reactive } from '../reactivity.js';
import { cx } from '../styles.js';
import { t } from '../translation.js';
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
 *  is next to the Send button, so it doesn't move as choices change. Its keyboard navigation, and
 *  closing it when the focus leaves it, work on HTML heads only. */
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
        <c.Div className="arc-model-picker" onKeyDown={closeOnEscape} htmlDiv={{ onKeyDown: moveInLists, onBlur }}>
            <m.Button className="arc-select arc-model-picker-btn" aria-haspopup="dialog" aria-expanded={open}
                title={t('Model and effort')} onClick={toggle} htmlButton={{ ref: buttonRef }}>
                {label} ▾
            </m.Button>
            {open && (
                <c.Div className="arc-model-popup" role="dialog" aria-label={t('Model and effort')}
                    htmlDiv={{ ref: popupRef }}>
                    {billing && billingText && (
                        <c.Div className={cx('arc-model-popup-billing', `arc-billing-${billing.kind}`)}>
                            {billingText}
                            {canSignIn && (
                                <m.Button className="arc-model-popup-sign-in" onClick={signIn}>
                                    {t('Sign in')}
                                </m.Button>
                            )}
                        </c.Div>
                    )}
                    <c.Div className="arc-model-popup-lists">
                        {harnesses.length > 1 && (
                            <c.Div className="arc-model-popup-list arc-model-popup-harnesses" role="listbox"
                                aria-label={t('Harness')}>
                                {harnesses.map(harness => renderOption(harness.id,
                                    <HarnessIcon harness={harness} />, harness === thread.harness,
                                    () => chooseHarness(harness), getHarnessTitle(harness)))}
                            </c.Div>
                        )}
                        {choices.length > 1 && (
                            <c.Div className="arc-model-popup-list arc-model-popup-models" role="listbox"
                                aria-label={t('Model')}>
                                {choices.filter(choice => choice.harness === thread.harness).map(choice => (
                                    renderOption(choice.key, choice.label, choice.key === currentKey,
                                        () => thread.setModel(choice.model, choice.harness.id), choice.label)))}
                            </c.Div>
                        )}
                        {efforts.length > 0 ? (
                            <c.Div className="arc-model-popup-list arc-model-popup-efforts" role="listbox"
                                aria-label={t('Effort')}>
                                {efforts.map(effort => renderOption(effort ?? '', getEffortLabel(effort),
                                    effort === thread.effort, () => {
                                        thread.setEffort(effort);
                                        close();
                                    }))}
                            </c.Div>
                        ) : choices.length > 1 && <c.Div className="arc-model-popup-list arc-model-popup-efforts" />}
                    </c.Div>
                    <Slot name="modelPicker.footer" context={{ thread }} />
                </c.Div>
            )}
        </c.Div>
    );

    function renderOption(key: string, content: ReactNode, selected: boolean, choose: () => void, title?: string) {
        return (
            <c.Div key={key} role="option" aria-selected={selected} title={title} aria-label={title}
                className={cx('arc-model-popup-option', selected && 'arc-selected')} onClick={choose} htmlDiv={{ tabIndex: selected ? 0 : -1 }}>
                {content}
            </c.Div>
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

    function onBlur(e: FocusEvent<HTMLDivElement>) {
        if (!e.currentTarget.contains(e.relatedTarget)) {
            setOpen(false);
        }
    }

    function closeOnEscape(e: ElementKeyEvent) {
        if (e.key === 'Escape' && open) {
            close();
            e.preventDefault();
        }
    }

    /** In the popup, Up and Down move within a list, Left and Right move to the chosen option of the
     *  adjacent list, and Enter or Space chooses (only on HTML heads, for now). */
    function moveInLists(e: KeyboardEvent<HTMLDivElement>) {
        const option = e.target instanceof HTMLElement ? e.target.closest<HTMLElement>('[role=option]') : null;
        const list = option?.closest('[role=listbox]');
        const lists = [...e.currentTarget.querySelectorAll<HTMLElement>('[role=listbox]')];
        if (option && list && (e.key === 'ArrowDown' || e.key === 'ArrowUp')) {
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

/** Shows `AgentHarness.icon` (on HTML heads), or else the initials of the harness's name. */
export function HarnessIcon(p: { harness: AgentHarness }) {
    const icon = p.harness.icon;
    const initials = (
        <m.Span className="arc-harness-icon arc-harness-initials" aria-hidden="true">
            {getInitials(getHarnessName(p.harness))}
        </m.Span>
    );
    return icon ? <c.Html fallback={initials}>{renderHarnessIconHtml(icon)}</c.Html> : initials;
}

/** Renders a harness's icon: SVG markup or the URL of a picture. */
function renderHarnessIconHtml(icon: string) {
    return icon.trimStart().startsWith('<svg')
        ? <span className="arc-harness-icon" aria-hidden="true" dangerouslySetInnerHTML={{ __html: icon }} />
        : <img className="arc-harness-icon" src={icon} alt="" />;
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
