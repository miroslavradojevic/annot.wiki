# Neuron patch classification

This is project wiki page for reference, notes, hints, etc... regading the project on neuron cell recognition using supervised machine learning. Source code for annotation and detection is the main contents of the repository. Idea is to classify the patches taken from the large mosaic and 

## WND-CHARM reminder
Some hints regarding this fantstic tool that's been used for feature extraction and classification (commands, helpful hints...)
Essential training
 
$ wndchrm **train** -o -d50 -R -r#1 -m /directory_with_annots ./path_to_ouput_mXY.fit 

-r#1 means train on all, unbalanced (#). 

After training it is possible to call 

$ wndchrm **test** -r#0.75 [feature extraction arguments] -vw  ./path_to/file.fit     path_to_report.html

$ wndchrm **test** -r#0.75 -d50 -o -m -p -vw/path_to/featureanalysis.txt  ./path_to/file.fit  /path_to/report.html

And classification is

$ wndchrm **classify**  -r#1  -d50 /path_to/file.fit     /path_to/dir_with/imgs

## Method for visualization of multidimensional features in 2d:

t-sne: http://lvdmaaten.github.io/tsne/

R script that reads .sig files from the annotation folders (so far those were 'neuron', 'astrocyte' and 'background'). it should be stored in the **parent folder containing those three** and sourced (ctrl+shift+S) as it automatically loads the path of the script file directory during the runtime - that path is used in the command that recursively lists the .sig files in annotation folders.  

```
#!r
rm(list=ls()) # clear

this.dir <- dirname(parent.frame(2)$ofile) # get current dir

library(tsne) # load tsne library (install if necessary)

# function to raed the .sig file
read.sig <- function(sig_path) {
  rd <- t(read.table(file.path(this.dir, sig_path), skip=2, header=F, sep="\t")$V1)
  return(as.vector(rd))
}

# load the dataset by reading .sig files
list_sigs   <- list.files(this.dir, pattern='.sig', recursive=TRUE, full.names=F)

# group them based on the directory name from the path
astrocytes <- list_sigs[grepl("astrocyte", list_sigs)]
background <- list_sigs[grepl("background", list_sigs)]
neurons    <- list_sigs[grepl("neuron", list_sigs)]

# create data frames and add category tag
astrocytes_feats      <- data.frame(do.call("rbind", lapply(file.path(astrocytes), read.sig)))
astrocytes_feats$CATEGORY <- rep("astrocyte", nrow(astrocytes_feats))

background_feats      <- data.frame(do.call("rbind", lapply(file.path(background), read.sig)))
background_feats$CATEGORY <- rep("background", nrow(background_feats))

neuron_feats          <- data.frame(do.call("rbind", lapply(file.path(neurons), read.sig)))
neuron_feats$CATEGORY <- rep("neuron", nrow(neuron_feats))

ds<-data.frame()
ds<-rbind(astrocytes_feats, background_feats, neuron_feats)

# tsne vizualization
colors = rainbow(length(unique(ds$CATEGORY)), alpha=0.4)
names(colors) = unique(ds$CATEGORY)
ecb = function(x,y){ 
  plot(x, type="p", col=colors[ds$CATEGORY], pch=20); 
  legend("topleft", c("astrocyte", "background","neuron"), pch=c(20,20,20), bty="n", col=colors, cex=0.75); # lwd=c(2.5,2.5),
}  # text(x,labels=ds$CATEGORY,col=colors[ds$CATEGORY]) 

tsne_iris = tsne(ds[,1:1059], epoch_callback = ecb, perplexity=30, max_iter=200)
cat("done.")

save(ds,file=file.path(this.dir,"ds.Rda")) # save perhaps
```

Gadea has a solution to read .sig into .xls and then load those .xls in R and carry out similar vizualization ([xls file](https://dl.dropboxusercontent.com/u/33368594/allSigFiles_Mm01.xls)):

```
#!r
require(gdata)
library(tsne) # laod tsne library

this.dir <- dirname(parent.frame(2)$ofile) # get current dir

### to compare
df = read.xls (file.path(this.dir,"allSigFiles_Mm01.xls"), sheet = 1, header = TRUE)

colors = rainbow(length(unique(df$label)), alpha=0.4)
names(colors) = unique(df$label)

ecb = function(x,y){ 
  plot(x, type="p", col=colors[df$label], pch=20); 
  legend("topleft", c("neuron", "background", "astrocyte"), pch=c(20,20,20), bty="n", col=colors, cex=0.75); # lwd=c(2.5,2.5),
}  # text(x,labels=ds$CATEGORY,col=colors[ds$CATEGORY]) 

tsne_iris = tsne(df[,2:length(df[1,])], epoch_callback = ecb, perplexity=30, max_iter=200)
cat("done")

save(df,file=file.path(this.dir,"df.Rda"))
```

There is one issue with this case [.xls stores up to 255 columns](https://support.office.com/en-nz/article/Excel-specifications-and-limits-1672b34d-7043-467e-8e27-269d656771c3) and we usually have more features than than, small feature set that was used has 1059 in total (and majority were rubbish out of that number - that's true). Still the visualizations from the .xls are not taking everything from the .sig file - that's something to consider. 

Experiment: Miguel annotation of mosaic m01.tif was visualized using both R readout and through .xls. Judging on the errors reported in t-sne convergence output - it seems as 200 iterations is a good choice (100 is not enough) - more than that not necessary and perplexity=30 will do the job. tsne visualization using 1059 features taken from the .sig (outcome of the first R script):

![1059.jpg.jpeg](https://bitbucket.org/repo/5Aq7n6/images/2667613616-1059.jpg.jpeg)

Here is how it looks with 255 features taken from .xls (outcome of the first R script):

![255.jpeg](https://bitbucket.org/repo/5Aq7n6/images/235860553-255.jpeg)

'Neurons' and 'astrocytes' switched the colours.

The difference was in the amount of features taken for visualization. If R is used to read .sig files, full set of them is loaded. Also, the amount of features used can be tweaked by subsituting 1059 with some other (lower) number. Also, each time you run tsne, you are likely to have sightly different plot as this algorithm has randomization, but nevertheless - neurons do localize on the boundary - that's the trend.

## Essentials
Ihor's web page for feature analysis: http://istealth.shinyapps.io/ShinyFeaturesWNDCHARM/

# SIFT features

These features have been calculated with this implementation in Java: http://fly.mpi-cbg.de/~saalfeld/Projects/javasift.html
To do this, it's necessary:

Java_SIFT.jar (http://fly.mpi-cbg.de/~saalfeld/Projects/download/Java_SIFT.jar)

imagescience.jar (http://www.imagescience.org/meijering/software/download/imagescience.jar)

Jama-1.0.2.jar (http://math.nist.gov/javanumerics/jama/#Package)

Later, [Weka](http://www.cs.waikato.ac.nz/ml/weka/) works to analyze the features, so it's neccesary:

weka.jar (version 3.7.1  http://goo.gl/NcjEqS)