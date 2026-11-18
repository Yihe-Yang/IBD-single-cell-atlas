# Run: Rscript GSE190564_HTODemux.R "D:/IBD/metadata"
# Requires Seurat and Matrix. Input: original HTO counts and verified GEO mapping.
suppressPackageStartupMessages(library(Seurat))
suppressPackageStartupMessages(library(Matrix))
args <- commandArgs(trailingOnly=TRUE)
root <- if (length(args)) args[1] else "D:/IBD/metadata"
h <- read.csv(gzfile(file.path(root,"GSE190564_Cell_HTO_Counts_v1.csv.gz")),
              check.names=FALSE, stringsAsFactors=FALSE)
m <- read.csv(file.path(root,"GSE190564_Library_HTO_Mapping_v1.csv"),
              check.names=FALSE, stringsAsFactors=FALSE, na.strings=NULL)
tags <- paste0("HTO",1:5)
stopifnot(nrow(h)==154320, !anyDuplicated(h$cell_uid),
          !anyDuplicated(paste(m$library_id,m$hashtag)),
          setequal(unique(h$library_id),m$library_id))
results <- list()
for (lib in sort(unique(h$library_id))) {
  message("Processing ",lib)
  s <- h[h$library_id==lib,]
  active <- sort(m$hashtag[m$library_id==lib])
  x <- t(as.matrix(s[,active,drop=FALSE]))
  stopifnot(all(is.finite(x)),all(x>=0),all(x==floor(x)))
  colnames(x) <- s$cell_uid
  keep <- colSums(x)>0
  obj <- CreateSeuratObject(counts=Matrix(x[,keep,drop=FALSE],sparse=TRUE),
                           assay="HTO",min.cells=0,min.features=0)
  obj <- NormalizeData(obj,assay="HTO",normalization.method="CLR",
                       margin=1,verbose=FALSE)
  out <- s[,c("cell_uid","library_id","barcode","total_counts",
             "n_genes_by_counts","pct_counts_mt")]
  for (q in c(0.95,0.99,0.995)) {
    demux <- HTODemux(obj,assay="HTO",positive.quantile=q,
                     seed=42,verbose=FALSE)
    md <- demux[[]]
    stopifnot(all(c("HTO_classification.global","hash.ID") %in% names(md)))
    cl <- as.character(md$HTO_classification.global)
    label <- ifelse(cl=="Singlet",as.character(md$hash.ID),cl)
    stopifnot(all(label %in% c(active,"Doublet","Negative")))
    full <- rep("Negative",nrow(s))
    ix <- match(rownames(md),s$cell_uid)
    stopifnot(!anyNA(ix),length(ix)==sum(keep))
    full[ix] <- label
    nm <- switch(as.character(q),"0.95"="call_95","0.99"="call_99","0.995"="call_995")
    out[[nm]] <- full
  }
  unused <- setdiff(tags,active)
  if(length(unused)) {
    unused_max <- apply(s[,unused,drop=FALSE],1,max)
    active_max <- apply(s[,active,drop=FALSE],1,max)
    out$unused_tag_dominant <- unused_max>=active_max & unused_max>0
  } else {
    out$unused_tag_dominant <- FALSE
  }
  out$stable_singlet <- out$call_99 %in% active &
    out$call_95==out$call_99 & out$call_995==out$call_99 &
    !out$unused_tag_dominant
  out$library_review_pending <- lib=="STR_CD45_S3"
  out$assignment_candidate <- out$stable_singlet & !out$library_review_pending
  results[[lib]] <- out
}
res <- do.call(rbind,results)
stopifnot(nrow(res)==nrow(h), !anyDuplicated(res$cell_uid),
          setequal(res$cell_uid,h$cell_uid))
res <- res[match(h$cell_uid,res$cell_uid),]
stopifnot(identical(res$cell_uid,h$cell_uid))
key <- paste(m$library_id,m$hashtag)
ix <- match(paste(res$library_id,res$call_99),key)
stopifnot(!anyNA(ix[res$assignment_candidate]))
for (col in c("donor_id","sample_uid","disease")) {
  res[[col]] <- ifelse(res$assignment_candidate,m[[col]][ix],"unknown")
}
f <- gzfile(file.path(root,"GSE190564_HTODemux_Calls_v1.csv.gz"),"wt")
write.csv(res,f,row.names=FALSE)
close(f)
summary <- do.call(rbind,lapply(split(res,res$library_id),function(z) {
  data.frame(library_id=z$library_id[1],n_cells=nrow(z),
             singlet99=sum(z$call_99 %in% tags),
             doublet99=sum(z$call_99=="Doublet"),
             negative99=sum(z$call_99=="Negative"),
             stable_singlets=sum(z$stable_singlet),
             unused_dominant=sum(z$unused_tag_dominant),
             assignment_candidates=sum(z$assignment_candidate))
}))
write.csv(summary,file.path(root,"GSE190564_HTODemux_Summary_v1.csv"),row.names=FALSE)
print(summary)
capture.output(sessionInfo(),file=file.path(root,"GSE190564_HTODemux_sessionInfo.txt"))
message("HTODemux computational checks: PASS; biological validation pending")
