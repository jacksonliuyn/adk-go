// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Package main provides a multi-agent system example showcasing:
// - agent transfer (router -> workflow)
// - workflow agents: sequential, parallel, loop
// - tools (GoogleSearch, agent-as-tool, exit loop)
// - session/artifacts/memory wiring in runners/servers
package main

import (
	"context"
	"fmt"
	"iter"
	"log"
	"os"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/agent"
	"google.golang.org/adk/agent/llmagent"
	"google.golang.org/adk/agent/workflowagents/loopagent"
	"google.golang.org/adk/agent/workflowagents/parallelagent"
	"google.golang.org/adk/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/artifact"
	"google.golang.org/adk/cmd/launcher"
	"google.golang.org/adk/cmd/launcher/full"
	"google.golang.org/adk/memory"
	"google.golang.org/adk/model"
	"google.golang.org/adk/model/gemini"
	"google.golang.org/adk/session"
	"google.golang.org/adk/tool"
	"google.golang.org/adk/tool/agenttool"
	"google.golang.org/adk/tool/exitlooptool"
	"google.golang.org/adk/tool/geminitool"
)

func saveTextPartsAsArtifacts(ctx agent.CallbackContext, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error) {
	if llmResponse == nil || llmResponse.Content == nil || llmResponseError != nil {
		return llmResponse, llmResponseError
	}
	if ctx.Artifacts() == nil {
		return llmResponse, llmResponseError
	}
	for i, part := range llmResponse.Content.Parts {
		if part == nil || (part.Text == "" && part.InlineData == nil) {
			continue
		}
		name := fmt.Sprintf("agent_%s_%s_%d", ctx.AgentName(), ctx.InvocationID(), i)
		if _, err := ctx.Artifacts().Save(ctx, name, part); err != nil {
			return nil, err
		}
	}
	return llmResponse, llmResponseError
}

func newMemoryIndexerAgent(name string) (agent.Agent, error) {
	return agent.New(agent.Config{
		Name:        name,
		Description: "Index the current session into memory for later recall.",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				msg := "memory: disabled (no MemoryService configured)"
				if ctx.Memory() != nil {
					if err := ctx.Memory().AddSession(ctx, ctx.Session()); err != nil {
						yield(nil, err)
						return
					}
					msg = "memory: indexed current session"
				}

				ev := session.NewEvent(ctx.InvocationID())
				ev.LLMResponse.Content = genai.NewContentFromText(msg, "model")
				ev.Actions.SkipSummarization = true
				yield(ev, nil)
			}
		},
	})
}

func newMemoryRecallAgent(name string) (agent.Agent, error) {
	return agent.New(agent.Config{
		Name:        name,
		Description: "Recall a few relevant snippets from memory based on the user request.",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				msg := "memory: disabled (no MemoryService configured)"
				if ctx.Memory() != nil {
					query := userText(ctx.UserContent())
					if query == "" {
						query = "summary"
					}
					resp, err := ctx.Memory().Search(ctx, query)
					if err != nil {
						yield(nil, err)
						return
					}
					msg = formatMemoryHits(query, resp)
				}

				ev := session.NewEvent(ctx.InvocationID())
				ev.LLMResponse.Content = genai.NewContentFromText(msg, "model")
				ev.Actions.SkipSummarization = true
				yield(ev, nil)
			}
		},
	})
}

func userText(c *genai.Content) string {
	if c == nil {
		return ""
	}
	var b strings.Builder
	for _, p := range c.Parts {
		if p == nil || p.Text == "" {
			continue
		}
		if b.Len() > 0 {
			b.WriteString(" ")
		}
		b.WriteString(strings.TrimSpace(p.Text))
	}
	s := strings.TrimSpace(b.String())
	if len(s) > 200 {
		return s[:200]
	}
	return s
}

func formatMemoryHits(query string, resp *memory.SearchResponse) string {
	if resp == nil || len(resp.Memories) == 0 {
		return fmt.Sprintf("memory: no hits for query %q", query)
	}

	var b strings.Builder
	fmt.Fprintf(&b, "memory: hits for query %q:\n", query)
	limit := 3
	if len(resp.Memories) < limit {
		limit = len(resp.Memories)
	}
	for i := 0; i < limit; i++ {
		entry := resp.Memories[i]
		fmt.Fprintf(&b, "- [%s] %s\n", entry.Author, contentText(entry.Content))
	}
	return b.String()
}

func contentText(c *genai.Content) string {
	if c == nil {
		return ""
	}
	var parts []string
	for _, p := range c.Parts {
		if p != nil && p.Text != "" {
			parts = append(parts, strings.TrimSpace(p.Text))
		}
	}
	return strings.Join(parts, " ")
}

func main() {
	ctx := context.Background()

	llm, err := gemini.NewModel(ctx, "gemini-2.5-flash", &genai.ClientConfig{
		APIKey: os.Getenv("GOOGLE_API_KEY"),
	})
	if err != nil {
		log.Fatalf("Failed to create model: %v", err)
	}

	// Specialized research agents to run in parallel.
	researchFacts, err := llmagent.New(llmagent.Config{
		Name:        "research_facts",
		Model:       llm,
		Description: "Find key facts and citations for the topic.",
		Instruction: "Use web search to gather 5-8 key facts (with sources) about the user's topic.",
		Tools: []tool.Tool{
			geminitool.GoogleSearch{},
		},
		AfterModelCallbacks: []llmagent.AfterModelCallback{saveTextPartsAsArtifacts},
	})
	if err != nil {
		log.Fatalf("Failed to create research_facts agent: %v", err)
	}

	researchRisks, err := llmagent.New(llmagent.Config{
		Name:        "research_risks",
		Model:       llm,
		Description: "Find risks, counterpoints, and open questions for the topic.",
		Instruction: "Use web search to find risks, counterpoints, and open questions about the user's topic.",
		Tools: []tool.Tool{
			geminitool.GoogleSearch{},
		},
		AfterModelCallbacks: []llmagent.AfterModelCallback{saveTextPartsAsArtifacts},
	})
	if err != nil {
		log.Fatalf("Failed to create research_risks agent: %v", err)
	}

	parallelResearch, err := parallelagent.New(parallelagent.Config{
		AgentConfig: agent.Config{
			Name:        "parallel_research",
			Description: "Run multiple researchers simultaneously and surface their findings.",
			SubAgents:   []agent.Agent{researchFacts, researchRisks},
		},
	})
	if err != nil {
		log.Fatalf("Failed to create parallel_research agent: %v", err)
	}

	// Draft agent demonstrates "agent as a tool" (agenttool) and can ask the researcher again for follow-ups.
	draft, err := llmagent.New(llmagent.Config{
		Name:        "draft_report",
		Model:       llm,
		Description: "Write a structured report (facts, risks, summary).",
		Instruction: "Write a short report answering the user request.\n" +
			"Structure: (1) facts (bullets), (2) risks/counterpoints, (3) 2-sentence summary.\n" +
			"If you need extra verification, call the research agent tool.",
		Tools: []tool.Tool{
			agenttool.New(researchFacts, &agenttool.Config{SkipSummarization: true}),
		},
		AfterModelCallbacks: []llmagent.AfterModelCallback{saveTextPartsAsArtifacts},
	})
	if err != nil {
		log.Fatalf("Failed to create draft_report agent: %v", err)
	}

	indexer, err := newMemoryIndexerAgent("memory_indexer")
	if err != nil {
		log.Fatalf("Failed to create memory_indexer agent: %v", err)
	}

	recall, err := newMemoryRecallAgent("memory_recall")
	if err != nil {
		log.Fatalf("Failed to create memory_recall agent: %v", err)
	}

	exitLoopTool, err := exitlooptool.New()
	if err != nil {
		log.Fatalf("Failed to create exit_loop tool: %v", err)
	}

	critic, err := llmagent.New(llmagent.Config{
		Name:                "critic",
		Model:               llm,
		Description:         "Critique the current draft and suggest improvements.",
		Instruction:         "Review the draft for correctness, missing caveats, and clarity. Suggest concrete edits.",
		AfterModelCallbacks: []llmagent.AfterModelCallback{saveTextPartsAsArtifacts},
	})
	if err != nil {
		log.Fatalf("Failed to create critic agent: %v", err)
	}

	editor, err := llmagent.New(llmagent.Config{
		Name:        "editor",
		Model:       llm,
		Description: "Apply critique and finalize; exit the loop when ready.",
		Instruction: "Revise the draft using the critique.\n" +
			"When the report looks good and complete, call exit_loop to finish.",
		Tools: []tool.Tool{
			exitLoopTool,
		},
		AfterModelCallbacks: []llmagent.AfterModelCallback{saveTextPartsAsArtifacts},
	})
	if err != nil {
		log.Fatalf("Failed to create editor agent: %v", err)
	}

	refine, err := loopagent.New(loopagent.Config{
		AgentConfig: agent.Config{
			Name:        "refine_loop",
			Description: "Iteratively critique and revise the report.",
			SubAgents:   []agent.Agent{critic, editor},
		},
		MaxIterations: 3,
	})
	if err != nil {
		log.Fatalf("Failed to create refine_loop agent: %v", err)
	}

	workflow, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:        "report_workflow",
			Description: "End-to-end multi-agent workflow to research, draft, recall, and refine a report.",
			SubAgents:   []agent.Agent{parallelResearch, draft, indexer, recall, refine},
		},
	})
	if err != nil {
		log.Fatalf("Failed to create report_workflow agent: %v", err)
	}

	// Router demonstrates transfer-to-agent (LLM chooses and transfers to report_workflow).
	router, err := llmagent.New(llmagent.Config{
		Name:        "router",
		Model:       llm,
		Description: "Routes user requests to the right sub-agent workflow.",
		Instruction: "You are a router.\n" +
			"If the user asks for a report/research/analysis, transfer to agent \"report_workflow\".\n" +
			"Otherwise, answer directly in one paragraph.",
		SubAgents:           []agent.Agent{workflow},
		AfterModelCallbacks: []llmagent.AfterModelCallback{saveTextPartsAsArtifacts},
	})
	if err != nil {
		log.Fatalf("Failed to create router agent: %v", err)
	}

	config := &launcher.Config{
		AgentLoader:     agent.NewSingleLoader(router),
		SessionService:  session.InMemoryService(),
		ArtifactService: artifact.InMemoryService(),
		MemoryService:   memory.InMemoryService(),
	}

	l := full.NewLauncher()
	if err = l.Execute(ctx, config, os.Args[1:]); err != nil {
		log.Fatalf("Run failed: %v\n\n%s", err, l.CommandLineSyntax())
	}
}
